import AudioCommon
import Foundation
import MLX
import MLXCommon
import MLXNN
import Tokenizers

/// Native MLX speech recognition for Cohere Transcribe 2 and Transcribe 2 Nano.
public final class CohereTranscribeV2Model: Module, SpeechRecognitionModel, @unchecked Sendable {
    private static let upstreamIds: Set<String> = [
        CohereTranscribeV2Variant.full.modelId, CohereTranscribeV2Variant.nano.modelId,
    ]
    private static let exportIds: Set<String> = [
        "aufklarer/Cohere-Transcribe-2-2B-MLX-8bit", "aufklarer/Cohere-Transcribe-2-Nano-MLX-8bit",
    ]
    private static let tokenizerFiles = ["tokenizer.json", "tokenizer_config.json", "processor_config.json"]
    public static let defaultModelId = CohereTranscribeV2Variant.full.modelId

    public let inputSampleRate: Int

    @ModuleInfo(key: "encoder") private var encoder: CohereV2Encoder
    @ModuleInfo(key: "decoder") private var decoder: CohereV2Decoder
    private let config: CohereV2Config
    private let processor: CohereV2ProcessorConfig
    private let tokenizer: any Tokenizers.Tokenizer
    private let frontend: CohereAudioFrontend
    private let mlxCacheLimitLease = MLXCacheLimitCoordinator.shared.acquireDefault()

    private init(
        config: CohereV2Config, processor: CohereV2ProcessorConfig, tokenizer: any Tokenizers.Tokenizer
    ) {
        self.config = config
        self.processor = processor
        self.tokenizer = tokenizer
        let audio = processor.featureExtractor
        inputSampleRate = audio.samplingRate
        frontend = CohereAudioFrontend(
            sampleRate: audio.samplingRate, nFFT: audio.nFft, winLength: audio.winLength,
            hopLength: audio.hopLength, melBins: audio.featureSize)
        _encoder.wrappedValue = CohereV2Encoder(config.encoderConfig)
        _decoder.wrappedValue = CohereV2Decoder(config.decoderConfig)
    }

    /// Downloads a released checkpoint, or loads a local Hub snapshot or MLX bundle.
    public static func load(
        _ modelPath: String = defaultModelId,
        offlineMode: Bool = false,
        progressHandler: ((Double) -> Void)? = nil
    ) async throws -> CohereTranscribeV2Model {
        let local = URL(fileURLWithPath: NSString(string: modelPath).expandingTildeInPath)
        if FileManager.default.fileExists(atPath: local.path) {
            return try await fromDirectory(local)
        }

        let directory = try HuggingFaceDownloader.getCacheDirectory(for: modelPath)
        if upstreamIds.contains(modelPath) {
            try await HuggingFaceDownloader.downloadFiles(
                modelId: modelPath, to: directory,
                files: ["config.json", "model.safetensors"] + tokenizerFiles,
                offlineMode: offlineMode, progressHandler: progressHandler)
        } else {
            try await HuggingFaceDownloader.downloadWeights(
                modelId: modelPath, to: directory, additionalFiles: tokenizerFiles,
                offlineMode: offlineMode, progressHandler: progressHandler)
        }
        return try await fromDirectory(directory)
    }

    /// Identifies supported Hub model IDs and local v2 bundles.
    public static func isV2Checkpoint(_ modelPath: String) -> Bool {
        if upstreamIds.contains(modelPath) || exportIds.contains(modelPath) { return true }
        let file = URL(fileURLWithPath: NSString(string: modelPath).expandingTildeInPath)
            .appendingPathComponent("config.json")
        guard let data = try? Data(contentsOf: file),
              let config = try? JSONSerialization.jsonObject(with: data) as? [String: Any]
        else { return false }
        return config["model_type"] as? String == "cohere_asr_v2"
    }

    public static func fromDirectory(_ directory: URL) async throws -> CohereTranscribeV2Model {
        let config = try CohereV2Config.decode(
            Data(contentsOf: directory.appendingPathComponent("config.json")))
        let processor = try CohereV2ProcessorConfig.decode(
            Data(contentsOf: directory.appendingPathComponent("processor_config.json")))
        let tokenizer = try await AutoTokenizer.from(modelFolder: directory)
        guard processor.featureExtractor.featureSize == config.encoderConfig.numMelBins,
              processor.prompt(language: nil, mode: .verbatim).allSatisfy({
                  tokenizer.convertTokenToId($0) != nil
              }),
              tokenizer.convertTokenToId(processor.promptTemplate[0]) == config.decoderStartTokenId
        else {
            throw CohereTranscribeError.incompatibleCheckpoint("processor_config.json or tokenizer.json")
        }

        let files = try FileManager.default.contentsOfDirectory(
            at: directory, includingPropertiesForKeys: nil).filter {
                $0.pathExtension == "safetensors" && $0.lastPathComponent.hasPrefix("model")
            }.sorted { $0.lastPathComponent < $1.lastPathComponent }
        guard !files.isEmpty else { throw CohereTranscribeError.noWeights(directory) }
        try Task.checkCancellation()

        let model = CohereTranscribeV2Model(config: config, processor: processor, tokenizer: tokenizer)
        var weights: [String: MLXArray] = [:]
        for file in files {
            weights.merge(normalizeCohereV2Weights(try MLX.loadArrays(url: file))) { _, new in new }
        }
        if let quant = config.quantization ?? config.quantizationConfig {
            try CohereTranscribeModel.validateQuantization(.init(bits: quant.bits, groupSize: quant.groupSize))
            guard quant.mode == nil || quant.mode == "affine" else {
                throw CohereTranscribeError.incompatibleCheckpoint("quantization mode")
            }
            MLXNN.quantize(model: model) { path, _ in
                weights["\(path).scales"] == nil ? nil : (quant.groupSize, quant.bits, .affine)
            }
        }
        try model.update(parameters: ModuleParameters.unflattened(weights), verify: .all)
        model.train(false)
        eval(model)
        return model
    }

    public func transcribe(audio: [Float], sampleRate: Int, language: String?) -> String {
        transcribe(audio: audio, sampleRate: sampleRate, language: language, mode: .verbatim)
    }

    public func transcribe(
        audio: [Float], sampleRate: Int, language: String? = nil,
        mode: CohereTranscriptMode, maxTokens: Int = 512
    ) -> String {
        transcribe(audio: audio, sampleRate: sampleRate, language: language, mode: mode,
                   maxTokens: maxTokens, firstToken: nil)
    }

    func transcribe(
        audio: [Float], sampleRate: Int, language: String?,
        mode: CohereTranscriptMode, maxTokens: Int, firstToken: (() -> Void)?
    ) -> String {
        guard sampleRate > 0, !audio.isEmpty, maxTokens > 0 else { return "" }
        let samples = sampleRate == inputSampleRate
            ? audio
            : AudioFileLoader.resample(audio, from: sampleRate, to: inputSampleRate)
        guard samples.count >= frontend.hopLength else { return "" }
        let prompt = processor.prompt(language: language, mode: mode).compactMap {
            tokenizer.convertTokenToId($0)
        }
        guard prompt.count == processor.promptTemplate.count else { return "" }
        let budget = min(maxTokens, config.decoderConfig.maxPositionEmbeddings - prompt.count)
        guard budget > 0 else { return "" }
        let settings = processor.featureExtractor
        let ranges = CohereTranscribeModel.energyChunkRanges(
            audio: samples, sampleRate: inputSampleRate,
            maximumDuration: Double(settings.maxAudioClipS), boundaryContext: settings.overlapChunkSecond,
            energyWindowSamples: inputSampleRate / 10)
        let chunks = ranges.enumerated().map { index, range in
            decodeChunk(Array(samples[range]), prompt: prompt, budget: budget,
                        firstToken: index == 0 ? firstToken : nil)
        }.filter { !$0.isEmpty }
        let languageCode = CohereTranscribeTokenizer.languageCode(for: language ?? "")
        let separator = ["zh", "ja"].contains(languageCode) ? "" : " "
        return chunks.joined(separator: separator)
    }

    private func decodeChunk(
        _ audio: [Float], prompt: [Int], budget: Int, firstToken: (() -> Void)?
    ) -> String {
        let frames = CohereAudioFrontend.normalizationFrameCount(
            sampleCount: audio.count, hopLength: frontend.hopLength)
        guard frames > 0 else { return "" }
        // Drop the extra centered STFT frame before the encoder. It is masked
        // in the upstream batched frontend and must not enter the attention.
        let features = frontend.extract(audio)[0..., 0..., 0..<frames]
        let states = encoder(features)
        var cache = decoder.makeCache(encoderStates: states)
        var input = MLXArray(prompt.map(Int32.init)).reshaped(1, -1)
        var tokens: [Int] = []
        for _ in 0..<budget {
            let token = decoder.nextToken(input, cache: &cache)
            if token == config.eosTokenId { break }
            if tokens.isEmpty { firstToken?() }
            tokens.append(token)
            input = MLXArray([Int32(token)]).reshaped(1, 1)
        }
        return tokenizer.decode(tokens: tokens, skipSpecialTokens: true)
            .trimmingCharacters(in: .whitespacesAndNewlines)
    }
}
