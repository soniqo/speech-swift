import AudioCommon
import Foundation
import MLX
import MLXCommon
import MLXNN
import Tokenizers

struct IssenEOTConfiguration: Decodable {
    let audioTapLayers: [Int]
    let textTapLayers: [Int]
    private let modelType: String
    private let formatVersion: Int
    private let precision: String
    private let sampleRate: Int
    private let maxAudioSeconds: Int

    static func decode(_ data: Data) throws -> Self {
        let decoder = JSONDecoder()
        decoder.keyDecodingStrategy = .convertFromSnakeCase
        let config = try decoder.decode(Self.self, from: data)
        guard config.modelType == "issen-eot-mlx", config.formatVersion == 1, config.precision == "bf16",
            config.sampleRate == IssenEOTInput.sampleRate, config.maxAudioSeconds == 15,
            config.audioTapLayers == [6, 12, 18], config.textTapLayers == [7, 14, 21, 28]
        else {
            throw AudioModelError.invalidConfiguration(
                model: "ISSEN-EOT", reason: "Expected the BF16 ISSEN-EOT MLX export, version 1")
        }
        return config
    }
}

/// ISSEN-EOT scores whether the user's current turn is complete after a VAD pause.
/// The model consumes up to 15 seconds of mono PCM with optional conversation text.
public final class IssenEOTModel: TurnCompletionProvider, @unchecked Sendable {
    public static let sampleRate = IssenEOTInput.sampleRate
    public static let windowSamples = IssenEOTInput.windowSamples
    public static let defaultThreshold: Float = 0.5

    private static let weightFiles = ["audio.safetensors", "text.safetensors", "head.safetensors"]
    private let config: IssenEOTConfiguration
    private let tokenizer: any Tokenizer
    private let audioEncoder: Qwen3AudioEncoder
    private let featureExtractor = WhisperFeatureExtractor()
    private let textDecoder: FloatTextModel
    private let head: IssenEOTHead
    // The encoder's position cache and the tokenizer are owned by this model.
    private let inferenceLock = NSLock()
    private let cacheLimitLease: MLXCacheLimitCoordinator.Lease?

    /// Load a BF16 ISSEN-EOT MLX bundle from disk.
    public static func fromDirectory(_ directory: URL) async throws -> IssenEOTModel {
        let config = try IssenEOTConfiguration.decode(Data(contentsOf: directory.appendingPathComponent("config.json")))
        let tokenizer = try await AutoTokenizer.from(modelFolder: directory)
        return try IssenEOTModel(directory: directory, config: config, tokenizer: tokenizer)
    }

    /// Download a compatible MLX export and load it using the local cache.
    public static func fromPretrained(
        modelId: String,
        cacheDir: URL? = nil,
        offlineMode: Bool = false,
        downloadOptions: DownloadOptions = .init(),
        progressHandler: ((Double) -> Void)? = nil
    ) async throws -> IssenEOTModel {
        let directory = try cacheDir ?? HuggingFaceDownloader.getCacheDirectory(for: modelId)
        try await HuggingFaceDownloader.downloadWeights(
            modelId: modelId, to: directory,
            additionalFiles: weightFiles + ["config.json", "tokenizer.json", "tokenizer_config.json"],
            offlineMode: offlineMode, downloadOptions: downloadOptions, progressHandler: progressHandler)
        return try await fromDirectory(directory)
    }

    private init(directory: URL, config: IssenEOTConfiguration, tokenizer: any Tokenizer) throws {
        self.config = config
        self.tokenizer = tokenizer
        self.cacheLimitLease = MLXCacheLimitCoordinator.shared.acquireDefault()
        let audioConfig = Qwen3AudioEncoderConfig.large
        let textConfig = TextDecoderConfig.large
        self.audioEncoder = Qwen3AudioEncoder(config: audioConfig)
        self.textDecoder = FloatTextModel(config: textConfig)
        self.head = IssenEOTHead(
            audioDim: audioConfig.dModel, textDim: textConfig.hiddenSize,
            audioTapCount: config.audioTapLayers.count, textTapCount: config.textTapLayers.count)
        for (file, module) in zip(Self.weightFiles, [audioEncoder, textDecoder, head] as [Module]) {
            try Task.checkCancellation()
            let url = directory.appendingPathComponent(file)
            do {
                let weights = try MLX.loadArrays(url: url)
                try module.update(parameters: .unflattened(weights), verify: .all)
                module.train(false)
                eval(module)
            } catch {
                throw AudioModelError.weightLoadingFailed(path: url.path, underlying: error)
            }
        }
    }

    /// Score user PCM at a VAD pause using the reference timing defaults.
    public func turnCompleteProbability(audio: [Float], sampleRate: Int) throws -> Float {
        try predict(audio: audio, sampleRate: sampleRate)
    }

    /// Score one audio window. Supply the observed VAD silence in `context` when available.
    public func predict(
        audio: [Float], sampleRate: Int = IssenEOTModel.sampleRate, context: IssenEOTContext = .init()
    ) throws -> Float {
        try IssenEOTInput.probability(logit(audio: audio, sampleRate: sampleRate, context: context))
    }

    func logit(audio: [Float], sampleRate: Int, context: IssenEOTContext) throws -> Float {
        let (waveform, prompt) = try IssenEOTInput.prepare(audio, sampleRate: sampleRate, context: context)
        let prosody = IssenEOTProsody.features(waveform)
        return try inferenceLock.withLock {
            try Task.checkCancellation()
            let (tokenIds, audioIndex) = try IssenEOTInput.tokenize(prompt, using: tokenizer)
            let features = featureExtractor.extractFeatures(waveform, includeFinalFrameInNormalization: false)
                .expandedDimensions(axis: 0).asType(.bfloat16)
            var taps: [MLXArray] = []
            let acoustic = audioEncoder.encode(features, preserveInputPrecision: true) { [self] index, states in
                if config.audioTapLayers.contains(index) {
                    taps.append(states)
                }
                if index == audioEncoder.layers.count - 1 {
                    return head.prosodyTap(states, taps: taps)
                }
                return states
            }
            let textEmbeddings = textDecoder.embeddings(for: MLXArray(tokenIds, [1, tokenIds.count]))
            let embeddings = concatenated([
                textEmbeddings[0..., 0..<audioIndex, 0...],
                acoustic.embeddings.expandedDimensions(axis: 0).asType(textEmbeddings.dtype),
                textEmbeddings[0..., (audioIndex + 1)..., 0...],
            ], axis: 1)
            // The final depth is the normalized sequence output in the reference predictor.
            let text = textDecoder.prefill(embeddings, tapping: Array(config.textTapLayers.dropLast()))
            let score = head(acousticStates: acoustic.acousticStates, sequence: text.sequence,
                             textTaps: text.taps, prosody: prosody).item(Float.self)
            guard score.isFinite else { throw IssenEOTInput.error("The model returned a non-finite score") }
            return score
        }
    }
}
