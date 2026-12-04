import AudioCommon
import Foundation

/// A nested MLX export may use the model's original `thinker_config` layout
/// or the flattened layout written by the MLX converter.
struct MLXBundleConfiguration {
    let size: ASRModelSize
    let bits: Int

    init(contentsOf url: URL) throws {
        let decoder = JSONDecoder()
        decoder.keyDecodingStrategy = .convertFromSnakeCase
        let metadata = try decoder.decode(Metadata.self, from: Data(contentsOf: url))
        let audio = metadata.thinkerConfig?.audioConfig ?? metadata.audioConfig
        let text = metadata.thinkerConfig?.textConfig ?? metadata.textConfig

        guard let audio, let text, let quantization = metadata.quantization ?? metadata.quantizationConfig,
              [4, 5, 8].contains(quantization.bits),
              let size = [ASRModelSize.small, .large].first(where: { audio.matches($0.audioConfig) && text.matches($0.textConfig) }),
              quantization.groupSize == size.textConfig.groupSize,
              quantization.mode == nil || quantization.mode == "affine"
        else { throw DownloadError.failedToDownload(url.path) }
        self.size = size
        self.bits = quantization.bits
    }

    private struct Metadata: Decodable {
        let thinkerConfig: Topology?
        let audioConfig: Audio?
        let textConfig: Text?
        let quantization: Quantization?
        let quantizationConfig: Quantization?
    }

    private struct Topology: Decodable {
        let audioConfig: Audio
        let textConfig: Text
    }

    private struct Audio: Decodable {
        let dModel, encoderLayers, encoderAttentionHeads, encoderFfnDim: Int
        let numMelBins, outputDim, downsampleHiddenSize: Int

        func matches(_ config: Qwen3AudioEncoderConfig) -> Bool {
            dModel == config.dModel && encoderLayers == config.encoderLayers
                && encoderAttentionHeads == config.encoderAttentionHeads && encoderFfnDim == config.encoderFFNDim
                && numMelBins == config.numMelBins && outputDim == config.outputDim
                && downsampleHiddenSize == config.downsampleHiddenSize
        }
    }

    private struct Text: Decodable {
        let hiddenSize, numHiddenLayers, numAttentionHeads, numKeyValueHeads: Int
        let vocabSize, headDim, intermediateSize: Int
        let tieWordEmbeddings: Bool

        func matches(_ config: TextDecoderConfig) -> Bool {
            hiddenSize == config.hiddenSize && numHiddenLayers == config.numLayers
                && numAttentionHeads == config.numHeads && numKeyValueHeads == config.numKVHeads
                && vocabSize == config.vocabSize && headDim == config.headDim
                && intermediateSize == config.intermediateSize && tieWordEmbeddings == config.tieWordEmbeddings
        }
    }

    private struct Quantization: Decodable {
        let bits, groupSize: Int
        let mode: String?
    }
}
