import Foundation
import XCTest
@testable import AudioCommon

final class HuggingFaceWeightBundleTests: XCTestCase {
    private let subfolder = "mlx/8bit"
    private let required = ["config.json", "vocab.json"]
    private let first = "model-00001-of-00002.safetensors"
    private let second = "model-00002-of-00002.safetensors"

    func testManifestSelectsOnlyTheIndexedBundleAndRootConfig() throws {
        let paths = (["config.json", "vocab.json", "model.safetensors.index.json", first, second,
                      "model.safetensors", "backup/model.safetensors"].map { "\(subfolder)/\($0)" })
            + ["config.json", "model.safetensors", "mlx/4bit/model.safetensors"]
        let manifest = RepoManifest(modelId: "org/model", revision: "main",
                                    files: paths.map { RepoFile(path: $0, size: 1, sha256: nil) })
        let selection = try HuggingFaceDownloader.weightBundleSelection(
            in: manifest, subfolder: subfolder, requiredFiles: Set(required),
            includedFiles: Set(required), indexData: shardIndex())
        XCTAssertEqual(Set(selection.map(\.path)), Set([
            "config.json", "\(subfolder)/config.json", "\(subfolder)/vocab.json",
            "\(subfolder)/model.safetensors.index.json", "\(subfolder)/\(first)", "\(subfolder)/\(second)"
        ]))
    }

    func testOfflineLoadsIndexedBundleWithoutRootConfig() async throws {
        let cache = try makeCache(with: [first, second, "model.safetensors"])
        defer { try? FileManager.default.removeItem(at: cache) }
        let weights = try await loadOffline(cache)
        XCTAssertEqual(weights.map(\.lastPathComponent), [first, second])
    }

    func testOfflineRejectsMissingShard() async throws {
        let cache = try makeCache(with: [first, "model.safetensors"])
        defer { try? FileManager.default.removeItem(at: cache) }
        do {
            _ = try await loadOffline(cache)
            XCTFail("Expected the cache check to reject the missing indexed shard")
        } catch is DownloadError {}
    }

    func testOfflineRejectsNumberedShardWithoutAnIndex() async throws {
        let cache = try makeCache(with: [first], indexed: false)
        defer { try? FileManager.default.removeItem(at: cache) }
        do {
            _ = try await loadOffline(cache)
            XCTFail("Expected the cache check to reject the unindexed shard")
        } catch is DownloadError {}
    }

    private func loadOffline(_ cache: URL) async throws -> [URL] {
        try await HuggingFaceDownloader.downloadWeights(
            modelId: "org/model", to: cache, subfolder: subfolder, requiredFiles: required,
            additionalFiles: ["merges.txt"], offlineMode: true)
    }

    private func makeCache(with weights: [String], indexed: Bool = true) throws -> URL {
        let cache = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        let bundle = cache.appendingPathComponent(subfolder)
        try FileManager.default.createDirectory(at: bundle, withIntermediateDirectories: true)
        for file in required + weights {
            try Data("{}".utf8).write(to: bundle.appendingPathComponent(file))
        }
        if indexed {
            try shardIndex().write(to: bundle.appendingPathComponent("model.safetensors.index.json"))
        }
        return cache
    }

    private func shardIndex() -> Data {
        Data(#"{"weight_map":{"audio_tower.layer":"\#(first)","model.layer":"\#(second)"}}"#.utf8)
    }
}
