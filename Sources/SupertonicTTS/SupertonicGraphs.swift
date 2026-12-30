#if canImport(CoreML)
import CoreML
import Foundation
import AudioCommon

// MARK: - MLMultiArray marshalling

enum SupertonicBridge {
    static func fp32(_ values: [Float], shape: [Int]) throws -> MLMultiArray {
        let arr = try MLMultiArray(shape: shape.map { NSNumber(value: $0) }, dataType: .float32)
        precondition(arr.count == values.count, "fp32 shape \(shape) != \(values.count)")
        let p = arr.dataPointer.bindMemory(to: Float.self, capacity: values.count)
        for i in 0..<values.count { p[i] = values[i] }
        return arr
    }

    static func int32(_ values: [Int32], shape: [Int]) throws -> MLMultiArray {
        let arr = try MLMultiArray(shape: shape.map { NSNumber(value: $0) }, dataType: .int32)
        precondition(arr.count == values.count, "int32 shape \(shape) != \(values.count)")
        let p = arr.dataPointer.bindMemory(to: Int32.self, capacity: values.count)
        for i in 0..<values.count { p[i] = values[i] }
        return arr
    }

    static func toFloat32(_ arr: MLMultiArray) -> [Float] {
        let n = arr.count
        var out = [Float](repeating: 0, count: n)
        switch arr.dataType {
        case .float32:
            let p = arr.dataPointer.bindMemory(to: Float.self, capacity: n)
            for i in 0..<n { out[i] = p[i] }
        case .float16:
            let p = arr.dataPointer.bindMemory(to: UInt16.self, capacity: n)
            for i in 0..<n { out[i] = float16BitsToFloat(p[i]) }
        case .double:
            let p = arr.dataPointer.bindMemory(to: Double.self, capacity: n)
            for i in 0..<n { out[i] = Float(p[i]) }
        case .int32:
            let p = arr.dataPointer.bindMemory(to: Int32.self, capacity: n)
            for i in 0..<n { out[i] = Float(p[i]) }
        @unknown default: break
        }
        return out
    }

    @inline(__always)
    static func float16BitsToFloat(_ bits: UInt16) -> Float {
        let sign = Float((bits >> 15) & 1)
        let exp = Int((bits >> 10) & 0x1F)
        let frac = Float(bits & 0x3FF)
        let s: Float = sign == 1 ? -1 : 1
        if exp == 0 { return s * (frac / 1024) * powf(2, -14) }
        if exp == 0x1F { return frac == 0 ? s * .infinity : .nan }
        return s * (1 + frac / 1024) * powf(2, Float(exp - 15))
    }

    /// Resolve a graph dir name to a compiled `.mlmodelc`: pass `.mlmodelc` through; compile a
    /// `.mlpackage` once into `<cacheDir>/compiled/`. CoreML's `MLModel(contentsOf:)` needs a
    /// compiled model — the Supertonic HF repo ships `.mlpackage`.
    static func compiledURL(name: String, in dir: URL, cacheDir: URL) throws -> URL {
        let fm = FileManager.default
        let mlmodelc = dir.appendingPathComponent("\(name).mlmodelc", isDirectory: true)
        if fm.fileExists(atPath: mlmodelc.path) { return mlmodelc }

        let pkg = dir.appendingPathComponent("\(name).mlpackage", isDirectory: true)
        guard fm.fileExists(atPath: pkg.path) else { throw SupertonicError.missingFile("\(name).mlpackage") }

        let compiledDir = cacheDir.appendingPathComponent("compiled", isDirectory: true)
        try fm.createDirectory(at: compiledDir, withIntermediateDirectories: true)
        let dest = compiledDir.appendingPathComponent("\(name).mlmodelc", isDirectory: true)
        if fm.fileExists(atPath: dest.path) { return dest }

        let tmp = try MLModel.compileModel(at: pkg)
        if fm.fileExists(atPath: dest.path) { try fm.removeItem(at: dest) }
        try fm.copyItem(at: tmp, to: dest)   // copy (tmp may be on a different volume), then load
        return dest
    }

    static func predict(_ model: MLModel, _ inputs: [String: MLMultiArray], output: String) throws -> MLMultiArray {
        let provider = try MLDictionaryFeatureProvider(
            dictionary: inputs.mapValues { MLFeatureValue(multiArray: $0) })
        let out = try model.prediction(from: provider)
        guard let arr = out.featureValue(for: output)?.multiArrayValue else {
            throw SupertonicError.inference("missing output '\(output)'")
        }
        return arr
    }

    static func latentConfiguration(
        computeUnits: MLComputeUnits, macOSVersion: OperatingSystemVersion?
    ) -> MLModelConfiguration {
        let config = MLModelConfiguration()
        config.computeUnits = computeUnits
        // On macOS 27.2, Metal can abort while reshaping a depthwise convolution
        // in either variable-length graph. Specialize for the actual length.
        if let version = macOSVersion, version.majorVersion == 27, version.minorVersion == 2,
           computeUnits == .all || computeUnits == .cpuAndGPU {
            config.optimizationHints.reshapeFrequency = .infrequent
        }
        return config
    }
}

// MARK: - the four flow-matching graphs

/// The fixed-size graphs live for the entire session. A chunk uses one pair of
/// variable-length graphs for all its denoising steps and the final waveform.
final class SupertonicGraphs {
    private let duration: MLModel
    private let encoder: MLModel
    let latent: SupertonicLatentCache<Latent>

    init(dir: URL, cacheDir: URL, computeUnits: MLComputeUnits) throws {
        let fixed = MLModelConfiguration()
        fixed.computeUnits = CoreMLComputeUnitsResolver.resolved(default: computeUnits)
        func url(_ name: String) throws -> URL {
            try SupertonicBridge.compiledURL(name: name, in: dir, cacheDir: cacheDir)
        }
        duration = try MLModel(contentsOf: url("DurationPredictor"), configuration: fixed)
        encoder = try MLModel(contentsOf: url("TextEncoder"), configuration: fixed)

        #if os(macOS)
        let version = ProcessInfo.processInfo.operatingSystemVersion
        #else
        let version: OperatingSystemVersion? = nil
        #endif
        let config = SupertonicBridge.latentConfiguration(computeUnits: fixed.computeUnits, macOSVersion: version)
        let vectorURL = try url("VectorEstimator")
        let vocoderURL = try url("Vocoder")
        let specialize = config.optimizationHints.reshapeFrequency == .infrequent
        latent = try SupertonicLatentCache(specialize: specialize) {
            try Latent(vector: MLModel(contentsOf: vectorURL, configuration: config),
                       vocoder: MLModel(contentsOf: vocoderURL, configuration: config))
        }
    }

    /// duration_predictor → predicted seconds.
    func predictDuration(textIds: MLMultiArray, styleDp: MLMultiArray, textMask: MLMultiArray) throws -> Float {
        let arr = try SupertonicBridge.predict(
            duration, ["text_ids": textIds, "style_dp": styleDp, "text_mask": textMask], output: "duration")
        return SupertonicBridge.toFloat32(arr).first ?? 0
    }

    /// text_encoder → text_emb [1,256,T] (flat row-major).
    func encodeText(textIds: MLMultiArray, styleTtl: MLMultiArray, textMask: MLMultiArray) throws -> MLMultiArray {
        try SupertonicBridge.predict(
            encoder, ["text_ids": textIds, "style_ttl": styleTtl, "text_mask": textMask], output: "text_emb")
    }

    struct Latent {
        fileprivate let vector: MLModel
        fileprivate let vocoder: MLModel

        /// One vector_estimator ODE step → denoised_latent [1,144,L] (flat).
        func vectorStep(noisy: MLMultiArray, textEmb: MLMultiArray, styleTtl: MLMultiArray,
                        latentMask: MLMultiArray, textMask: MLMultiArray,
                        currentStep: MLMultiArray, totalStep: MLMultiArray) throws -> MLMultiArray {
            try SupertonicBridge.predict(vector, [
                "noisy_latent": noisy, "text_emb": textEmb, "style_ttl": styleTtl,
                "latent_mask": latentMask, "text_mask": textMask,
                "current_step": currentStep, "total_step": totalStep,
            ], output: "denoised_latent")
        }

        /// vocoder → wav [1, 3072*L].
        func vocode(latent: MLMultiArray) throws -> [Float] {
            SupertonicBridge.toFloat32(try SupertonicBridge.predict(vocoder, ["latent": latent], output: "wav"))
        }
    }
}
/// Core ML keeps a Metal plan for each shape on a specialized model instance.
/// A single pair serves the entire chunk, including all denoising steps.
final class SupertonicLatentCache<Models> {
    private let shared: Models?
    private let load: () throws -> Models
    private let lock = NSLock()
    private var specialized: Models?
    private var lengths: Set<Int> = []

    init(specialize: Bool, load: @escaping () throws -> Models) throws {
        self.load = load
        let models = try load()
        shared = specialize ? nil : models
        specialized = specialize ? models : nil
    }

    func withModels<Result>(for length: Int, _ run: (Models) throws -> Result) throws -> Result {
        if let shared { return try run(shared) }
        return try lock.withLock {
            // Keep at most four lengths. Release the old pair before loading:
            // overlapping instances can share the same underlying Metal plans.
            if lengths.count >= 4 && !lengths.contains(length) {
                specialized = nil
                lengths.removeAll(keepingCapacity: true)
            }
            let models = try specialized ?? load()
            specialized = models
            lengths.insert(length)
            return try run(models)
        }
    }
}
#endif
