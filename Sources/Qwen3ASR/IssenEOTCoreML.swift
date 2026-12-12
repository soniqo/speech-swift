#if canImport(CoreML)
import AudioCommon
import CoreML
import Foundation
import Tokenizers

struct IssenEOTCoreMLConfiguration: Decodable {
    let maxPromptTokens: Int
    private let modelType: String
    private let formatVersion: Int
    private let precision: String
    private let sampleRate: Int
    private let maxAudioSeconds: Int

    static func decode(_ data: Data) throws -> Self {
        let decoder = JSONDecoder()
        decoder.keyDecodingStrategy = .convertFromSnakeCase
        let config = try decoder.decode(Self.self, from: data)
        guard config.modelType == "issen-eot-coreml", config.formatVersion == 1,
            ["fp16", "int8", "int4"].contains(config.precision),
            config.sampleRate == IssenEOTInput.sampleRate, config.maxAudioSeconds == 15,
            config.maxPromptTokens == 2048
        else {
            throw AudioModelError.invalidConfiguration(
                model: "ISSEN-EOT", reason: "Expected a supported ISSEN-EOT Core ML export")
        }
        return config
    }
}

/// Native Core ML end-of-turn scoring for mono PCM and optional conversation text.
public final class IssenEOTCoreMLModel: TurnCompletionProvider, @unchecked Sendable {
    public static let defaultModelId = "aufklarer/ISSEN-EOT-CoreML"
    public static let sampleRate = IssenEOTInput.sampleRate
    public static let windowSamples = IssenEOTInput.windowSamples
    public static let defaultThreshold: Float = 0.5

    private static let modelNames = ["audio_encoder", "text_front", "text_readout"]
    private let configuration: IssenEOTCoreMLConfiguration
    private let tokenizer: any Tokenizer
    private let featureExtractor = WhisperFeatureExtractor()
    private let models: [MLModel]
    private let inferenceLock = NSLock()

    /// Load the three compiled Core ML models and tokenizer from a local bundle.
    public static func fromDirectory(
        _ directory: URL, computeUnits: MLComputeUnits = .cpuOnly
    ) async throws -> IssenEOTCoreMLModel {
        let data = try Data(contentsOf: directory.appendingPathComponent("config.json"))
        let configuration = try IssenEOTCoreMLConfiguration.decode(data)
        let tokenizer = try await AutoTokenizer.from(modelFolder: directory)
        let models = try modelNames.map { name in
            try Task.checkCancellation()
            return try CoreMLLoader.load(
                url: directory.appendingPathComponent(name + ".mlmodelc", isDirectory: true),
                computeUnits: computeUnits, name: "issen-eot-" + name)
        }
        return IssenEOTCoreMLModel(configuration: configuration, tokenizer: tokenizer, models: models)
    }

    /// Download the compiled bundle or use an existing local cache.
    public static func fromPretrained(
        modelId: String = defaultModelId,
        cacheDir: URL? = nil,
        offlineMode: Bool = false,
        computeUnits: MLComputeUnits = .cpuOnly,
        downloadOptions: DownloadOptions = .init(),
        progressHandler: ((Double) -> Void)? = nil
    ) async throws -> IssenEOTCoreMLModel {
        let directory = try cacheDir ?? HuggingFaceDownloader.getCacheDirectory(for: modelId)
        try await HuggingFaceDownloader.downloadWeights(
            modelId: modelId, to: directory,
            additionalFiles: modelNames.map { "\($0).mlmodelc/**" } + ["tokenizer.json", "tokenizer_config.json"],
            offlineMode: offlineMode, downloadOptions: downloadOptions, progressHandler: progressHandler)
        return try await fromDirectory(directory, computeUnits: computeUnits)
    }

    private init(
        configuration: IssenEOTCoreMLConfiguration, tokenizer: any Tokenizer, models: [MLModel]
    ) {
        self.configuration = configuration
        self.tokenizer = tokenizer
        self.models = models
    }

    /// Score user PCM at a VAD pause using the reference timing defaults.
    public func turnCompleteProbability(audio: [Float], sampleRate: Int) throws -> Float {
        try predict(audio: audio, sampleRate: sampleRate)
    }

    /// Supply the observed VAD silence in `context` when available.
    public func predict(
        audio: [Float], sampleRate: Int = IssenEOTCoreMLModel.sampleRate, context: IssenEOTContext = .init()
    ) throws -> Float {
        try IssenEOTInput.probability(logit(audio: audio, sampleRate: sampleRate, context: context))
    }

    func logit(audio: [Float], sampleRate: Int, context: IssenEOTContext) throws -> Float {
        let (waveform, prompt) = try IssenEOTInput.prepare(audio, sampleRate: sampleRate, context: context)
        let prosody = IssenEOTProsody.features(waveform)
        return try inferenceLock.withLock {
            try autoreleasepool {
                try Task.checkCancellation()
                let (tokens, audioIndex) = try IssenEOTInput.tokenize(prompt, using: tokenizer)
                let mel = featureExtractor.extractFeaturesRaw(waveform, includeFinalFrameInNormalization: false)
                let input = IssenEOTCoreMLInput(mel)
                let tokenCount = tokens.count - 1 + input.audioTokens
                guard tokenCount <= configuration.maxPromptTokens else {
                    throw IssenEOTInput.error("The prompt exceeds the Core ML token limit")
                }

                let audio = try Self.predict(models[0], inputs: input.features())
                let text = try input.textFeatures(
                    tokens: tokens, audioIndex: audioIndex, audioEmbeddings: Self.require(audio, "audio_embeddings"))
                let front = try Self.predict(models[1], inputs: text.features)
                let result = try Self.predict(models[2], inputs: [
                    "hidden": Self.require(front, "hidden"),
                    "depth_7": Self.require(front, "depth_7"),
                    "depth_14": Self.require(front, "depth_14"),
                    "causal_bias": text.causalBias,
                    "acoustic_features": Self.require(audio, "acoustic_features"),
                    "prosody": IssenEOTCoreMLInput.array(prosody, shape: [1, 16], dataType: .float32),
                ])
                let score = try Self.require(result, "logit")[0].floatValue
                guard score.isFinite else { throw IssenEOTInput.error("The model returned a non-finite score") }
                return score
            }
        }
    }

    private static func predict(_ model: MLModel, inputs: [String: MLMultiArray]) throws -> MLFeatureProvider {
        try model.prediction(
            from: MLDictionaryFeatureProvider(dictionary: inputs.mapValues { MLFeatureValue(multiArray: $0) }))
    }

    private static func require(_ output: MLFeatureProvider, _ name: String) throws -> MLMultiArray {
        guard let value = output.featureValue(for: name)?.multiArrayValue, value.count > 0 else {
            throw IssenEOTInput.error("Core ML output \(name) is missing")
        }
        return value
    }
}

struct IssenEOTCoreMLInput {
    let audioTokens: Int
    let chunkWidth: Int
    let chunkCount: Int
    private let mel: MelFeatures

    init(_ mel: MelFeatures) {
        self.mel = mel
        self.chunkCount = (mel.timeFrames + 99) / 100
        self.chunkWidth = min(100, mel.timeFrames)
        self.audioTokens = mel.timeFrames / 100 * 13 + (mel.timeFrames % 100 + 7) / 8
    }

    func features() throws -> [String: MLMultiArray] {
        var chunks = [Float](repeating: 0, count: chunkCount * mel.melBins * chunkWidth)
        for chunk in 0..<chunkCount {
            let count = min(chunkWidth, mel.timeFrames - chunk * 100)
            for bin in 0..<mel.melBins {
                let source = bin * mel.timeFrames + chunk * 100
                let destination = (chunk * mel.melBins + bin) * chunkWidth
                chunks.replaceSubrange(destination..<(destination + count),
                                       with: mel.data[source..<(source + count)])
            }
        }
        var mask = [Float](repeating: 0, count: audioTokens * audioTokens)
        for row in 0..<audioTokens {
            for column in 0..<audioTokens where row / 104 != column / 104 {
                mask[row * audioTokens + column] = -1e4
            }
        }
        let tail = max(0, audioTokens - 16)
        let body = tail == 0 ? 0..<audioTokens : max(0, tail - 48)..<tail
        return try [
            "mel_chunks": Self.array(chunks, shape: [chunkCount, 1, mel.melBins, chunkWidth], dataType: .float32),
            "attention_bias": Self.array(mask, shape: [1, 1, audioTokens, audioTokens], dataType: .float32),
            "body_indices": Self.array(body.map(Int32.init), shape: [body.count], dataType: .int32),
        ]
    }

    func textFeatures(
        tokens: [Int32], audioIndex: Int, audioEmbeddings: MLMultiArray
    ) throws -> (features: [String: MLMultiArray], causalBias: MLMultiArray) {
        var tokens = tokens
        tokens.replaceSubrange(
            audioIndex...audioIndex, with: repeatElement(Int32(Qwen3ASRTokens.audioTokenId), count: audioTokens))
        var indices = [Int32](repeating: 0, count: tokens.count)
        indices.replaceSubrange(audioIndex..<(audioIndex + audioTokens), with: (0..<audioTokens).map(Int32.init))
        var mask = [Float](repeating: 0, count: tokens.count * tokens.count)
        for row in 0..<tokens.count {
            for column in (row + 1)..<tokens.count {
                mask[row * tokens.count + column] = -1e4
            }
        }
        let causalBias = try Self.array(mask, shape: [1, 1, tokens.count, tokens.count], dataType: .float32)
        return try ([
            "token_ids": Self.array(tokens, shape: [tokens.count], dataType: .int32),
            "audio_indices": Self.array(indices, shape: [tokens.count], dataType: .int32),
            "audio_embeddings": audioEmbeddings,
            "causal_bias": causalBias,
        ], causalBias)
    }

    static func array<T>(
        _ values: [T], shape: [Int], dataType: MLMultiArrayDataType
    ) throws -> MLMultiArray {
        let array = try MLMultiArray(shape: shape.map(NSNumber.init(value:)), dataType: dataType)
        values.withUnsafeBufferPointer { source in
            if let base = source.baseAddress {
                array.dataPointer.assumingMemoryBound(to: T.self).update(from: base, count: values.count)
            }
        }
        return array
    }
}

#endif
