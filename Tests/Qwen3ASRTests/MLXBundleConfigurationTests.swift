import Foundation
import XCTest
@testable import Qwen3ASR

final class MLXBundleConfigurationTests: XCTestCase {
    func testFlattenedConfigUsesModelDimensionsAndQuantization() throws {
        let config = try readConfig(for: .large, bits: 5, flattened: true)
        XCTAssertEqual(config.size, .large)
        XCTAssertEqual(config.bits, 5)
    }

    func testThinkerConfigUsesModelDimensionsAndQuantization() throws {
        let config = try readConfig(for: .small, bits: 8, flattened: false)
        XCTAssertEqual(config.size, .small)
        XCTAssertEqual(config.bits, 8)
    }

    func testUnsupportedQuantizationFailsBeforeModelCreation() {
        XCTAssertThrowsError(try readConfig(for: .large, bits: 4, flattened: true, groupSize: 128))
    }

    private func readConfig(
        for size: ASRModelSize, bits: Int, flattened: Bool, groupSize: Int = 64
    ) throws -> MLXBundleConfiguration {
        let encoder = size.audioConfig
        let decoder = size.textConfig
        let topology: [String: Any] = [
            "audio_config": [
                "d_model": encoder.dModel, "encoder_layers": encoder.encoderLayers,
                "encoder_attention_heads": encoder.encoderAttentionHeads, "encoder_ffn_dim": encoder.encoderFFNDim,
                "num_mel_bins": encoder.numMelBins, "output_dim": encoder.outputDim,
                "downsample_hidden_size": encoder.downsampleHiddenSize,
            ],
            "text_config": [
                "hidden_size": decoder.hiddenSize, "num_hidden_layers": decoder.numLayers,
                "num_attention_heads": decoder.numHeads, "num_key_value_heads": decoder.numKVHeads,
                "vocab_size": decoder.vocabSize, "head_dim": decoder.headDim,
                "intermediate_size": decoder.intermediateSize, "tie_word_embeddings": decoder.tieWordEmbeddings,
            ],
        ]
        var metadata = flattened ? topology : ["thinker_config": topology]
        metadata[flattened ? "quantization" : "quantization_config"] = ["bits": bits, "group_size": groupSize]
        let url = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        defer { try? FileManager.default.removeItem(at: url) }
        try JSONSerialization.data(withJSONObject: metadata).write(to: url)
        return try MLXBundleConfiguration(contentsOf: url)
    }
}
