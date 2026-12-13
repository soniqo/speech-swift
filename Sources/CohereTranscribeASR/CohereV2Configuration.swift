import Foundation

public enum CohereTranscribeV2Variant: Sendable {
    case full
    case nano

    public var modelId: String {
        switch self {
        case .full: "CohereLabs/cohere-transcribe-2.0"
        case .nano: "CohereLabs/cohere-transcribe-2.0-nano"
        }
    }
}

public enum CohereTranscriptMode: String, Sendable {
    case verbatim
    case clean
}

struct CohereV2RoPEConfig: Decodable {
    let ropeTheta: Float
}

struct CohereV2EncoderConfig: Decodable {
    let hiddenSize: Int
    let numHiddenLayers: Int
    let numAttentionHeads: Int
    let intermediateSize: Int
    let attentionBias: Bool
    let attentionOutputBias: Bool
    let mlpBias: Bool
    let rmsNormEps: Float
    let ropeParameters: CohereV2RoPEConfig
    let convolutionBias: Bool
    let convKernelSize: Int
    let subsamplingFactor: Int
    let subsamplingConvChannels: Int
    let subsamplingConvKernelSize: Int
    let subsamplingConvStride: Int
    let numMelBins: Int
    let feedForwardResidualScale: Float
}

struct CohereV2DecoderConfig: Decodable {
    let vocabSize: Int
    let hiddenSize: Int
    let numHiddenLayers: Int
    let numAttentionHeads: Int
    let numKeyValueHeads: Int
    let headDim: Int
    let intermediateSize: Int
    let rmsNormEps: Float
    let ropeParameters: CohereV2RoPEConfig
    let attentionBias: Bool
    let mlpBias: Bool
    let maxPositionEmbeddings: Int
    let encoderHiddenSize: Int
}

struct CohereV2Config: Decodable {
    struct Quantization: Decodable {
        let bits: Int
        let groupSize: Int
        let mode: String?
    }

    let modelType: String
    let encoderConfig: CohereV2EncoderConfig
    let decoderConfig: CohereV2DecoderConfig
    let decoderStartTokenId: Int
    let eosTokenId: Int
    let tieWordEmbeddings: Bool
    let quantization: Quantization?
    let quantizationConfig: Quantization?

    static func decode(_ data: Data) throws -> Self {
        let decoder = JSONDecoder()
        decoder.keyDecodingStrategy = .convertFromSnakeCase
        let config = try decoder.decode(Self.self, from: data)
        let encoder = config.encoderConfig
        let text = config.decoderConfig
        guard config.modelType == "cohere_asr_v2",
              config.tieWordEmbeddings,
              encoder.subsamplingFactor == 8,
              encoder.subsamplingConvStride == 2,
              encoder.subsamplingConvKernelSize == 3,
              encoder.numMelBins >= encoder.subsamplingFactor,
              encoder.numMelBins.isMultiple(of: encoder.subsamplingFactor),
              encoder.numAttentionHeads > 0,
              encoder.hiddenSize > 0,
              encoder.hiddenSize.isMultiple(of: encoder.numAttentionHeads),
              encoder.subsamplingConvChannels > 0,
              encoder.numHiddenLayers > 0,
              encoder.intermediateSize > 0,
              encoder.convKernelSize > 0,
              !encoder.convKernelSize.isMultiple(of: 2),
              text.encoderHiddenSize == encoder.hiddenSize,
              text.hiddenSize > 0,
              text.numHiddenLayers > 0,
              text.intermediateSize > 0,
              text.numKeyValueHeads > 0,
              text.numAttentionHeads > 0,
              text.numAttentionHeads.isMultiple(of: text.numKeyValueHeads),
              text.headDim > 0,
              text.vocabSize > 0,
              text.maxPositionEmbeddings > 6,
              (0..<text.vocabSize).contains(config.eosTokenId),
              (0..<text.vocabSize).contains(config.decoderStartTokenId) else {
            throw CohereTranscribeError.incompatibleCheckpoint(config.modelType)
        }
        return config
    }
}

struct CohereV2ProcessorConfig: Decodable {
    struct FeatureExtractor: Decodable {
        let samplingRate: Int
        let nFft: Int
        let winLength: Int
        let hopLength: Int
        let featureSize: Int
        let maxAudioClipS: Int
        let overlapChunkSecond: Double
    }

    struct PromptSlots: Decodable {
        struct Language: Decodable {
            let values: [String]
            let auto: String
        }
        let language: Language
    }

    let featureExtractor: FeatureExtractor
    let promptTemplate: [String]
    let promptSlots: PromptSlots

    static func decode(_ data: Data) throws -> Self {
        let decoder = JSONDecoder()
        decoder.keyDecodingStrategy = .convertFromSnakeCase
        let config = try decoder.decode(Self.self, from: data)
        let audio = config.featureExtractor
        guard audio.samplingRate > 0, audio.hopLength > 0,
              audio.winLength > 0, audio.nFft >= audio.winLength,
              audio.maxAudioClipS > 0, audio.overlapChunkSecond.isFinite,
              audio.overlapChunkSecond >= 0,
              audio.overlapChunkSecond < Double(audio.maxAudioClipS),
              !config.promptTemplate.isEmpty else {
            throw CohereTranscribeError.incompatibleCheckpoint("processor_config.json")
        }
        return config
    }

    func prompt(language: String?, mode: CohereTranscriptMode) -> [String] {
        let languageSlot = promptSlots.language
        let requested = language?.lowercased()
        let code = CohereTranscribeTokenizer.languageCode(for: requested ?? "")
        let resolved = languageSlot.values.contains(code) ? code : languageSlot.auto
        return promptTemplate.map {
            $0.replacingOccurrences(of: "{language}", with: resolved)
                .replacingOccurrences(of: "{transcript_mode}", with: mode.rawValue)
        }
    }
}
