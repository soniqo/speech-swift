import Foundation
import os

extension HuggingFaceDownloader {
    /// Download a safetensors bundle from one repository subdirectory. Returns
    /// the weight files in load order, using the shard index when present.
    /// The repository root config is fetched when present for Hub attribution.
    public static func downloadWeights(
        modelId: String,
        to directory: URL,
        subfolder: String,
        requiredFiles: [String],
        additionalFiles: [String] = [],
        offlineMode: Bool = false,
        downloadOptions: DownloadOptions = .init(),
        progressHandler: ((Double) -> Void)? = nil
    ) async throws -> [URL] {
        let bundle = try validatedLocalPath(directory: directory, relativePath: subfolder)
        let required = try Set(requiredFiles.map(validatedRemoteFileName))
        let included = try required.union(additionalFiles.map(validatedRemoteFileName))

        if offlineMode {
            let weights = try cachedWeightBundle(at: bundle, requiredFiles: required)
            progressHandler?(1.0)
            return weights
        }

        do {
            try await performDownload(
                modelId: modelId, directory: directory, retryDelaysSeconds: nil,
                downloadOptions: downloadOptions,
                progressHandler: { fraction, _, _, _ in progressHandler?(fraction) }
            ) {
                let manifest = try await fetchManifest(modelId: modelId)
                let indexPath = "\(subfolder)/\(safetensorsIndexName)"
                let indexData: Data?
                if manifest.file(at: indexPath) != nil {
                    indexData = try await fetchShardIndex(modelId: modelId, relativePath: indexPath)
                } else {
                    indexData = nil
                }
                return try weightBundleSelection(
                    in: manifest, subfolder: subfolder, requiredFiles: required,
                    includedFiles: included, indexData: indexData)
            }
        } catch let error as DownloadError {
            guard isLikelyNetworkFailure(error),
                  let weights = try? cachedWeightBundle(at: bundle, requiredFiles: required)
            else { throw error }
            AudioLog.download.warning(
                "\(modelId, privacy: .public): Hub unreachable, using the complete cache in \(bundle.path, privacy: .public)")
            progressHandler?(1.0)
            return weights
        }
        return try cachedWeightBundle(at: bundle, requiredFiles: required)
    }

    static func weightBundleSelection(
        in manifest: RepoManifest,
        subfolder: String,
        requiredFiles: Set<String>,
        includedFiles: Set<String>,
        indexData: Data?
    ) throws -> [RepoFile] {
        let prefix = subfolder + "/"
        let members = manifest.files.filter {
            $0.path.hasPrefix(prefix) && !$0.path.dropFirst(prefix.count).contains("/")
        }
        let names = Set(members.map { String($0.path.dropFirst(prefix.count)) })
        guard requiredFiles.isSubset(of: names),
              let weights = bundleWeightNames(among: names, indexData: indexData)
        else { throw DownloadError.failedToDownload("\(manifest.modelId)/\(subfolder)") }

        let selected = includedFiles.union(weights).union([safetensorsIndexName])
        let bundle = members.filter { selected.contains(String($0.path.dropFirst(prefix.count))) }
        return bundle + [manifest.file(at: "config.json")].compactMap { $0 }
    }

    private static func cachedWeightBundle(at directory: URL, requiredFiles: Set<String>) throws -> [URL] {
        let fm = FileManager.default
        let contents = (try? fm.contentsOfDirectory(at: directory, includingPropertiesForKeys: [.isRegularFileKey])) ?? []
        let names = Set(contents.filter {
            (try? $0.resourceValues(forKeys: [.isRegularFileKey]).isRegularFile) == true
        }.map(\.lastPathComponent))
        let indexURL = directory.appendingPathComponent(safetensorsIndexName)
        let index = fm.fileExists(atPath: indexURL.path) ? try Data(contentsOf: indexURL) : nil
        guard requiredFiles.isSubset(of: names),
              let weights = bundleWeightNames(among: names, indexData: index)
        else { throw DownloadError.failedToDownload(directory.path) }

        return try weights.sorted().map { try validatedLocalPath(directory: directory, fileName: $0) }
    }

    private static func bundleWeightNames(among names: Set<String>, indexData: Data?) -> Set<String>? {
        if let indexData {
            guard let shards = shardNames(in: indexData),
                  !shards.isEmpty,
                  shards.allSatisfy({ $0.hasSuffix(".safetensors") && (try? validatedRemoteFileName($0)) != nil }),
                  shards.isSubset(of: names)
            else { return nil }
            return shards
        }

        let weights = names.filter { $0.hasSuffix(".safetensors") }
        guard !weights.isEmpty,
              !weights.contains(where: { $0.range(of: #"-\d+-of-\d+\.safetensors$"#, options: .regularExpression) != nil })
        else { return nil }
        return weights
    }
}
