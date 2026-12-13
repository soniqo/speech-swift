import Foundation
import MLX
import XCTest
@testable import NemotronTranscribeASR

final class NemotronTranscribeTests: XCTestCase {
    func testCheckpointDecodesLayerPatternAndStepLimits() throws {
        let config = try NemotronTranscribeConfiguration.checkpoint(from: checkpoint())
        XCTAssertEqual(config.text.hybridOverridePattern, "ME*-")
        XCTAssertEqual(config.text.numHiddenLayers, 4)
        XCTAssertEqual(config.text.timeStepLimitMin, 0.001)
        XCTAssertEqual(config.text.timeStepLimitMax, .infinity)
        XCTAssertEqual(config.outputDimension, config.text.hiddenSize)
        XCTAssertEqual(config.preprocessor.sampleRate, 16_000)
        XCTAssertEqual(config.speaker.modules.numSpeakers, 8)
    }

    func testCheckpointRejectsUnknownLayerAndQuantization() throws {
        XCTAssertThrowsError(try NemotronTranscribeConfiguration.checkpoint(
            from: checkpoint(layer: "unknown")))
        XCTAssertThrowsError(try NemotronTranscribeConfiguration.checkpoint(
            from: checkpoint(quantization: "FP8")))
    }

    func testFP8WeightDecodesSignedAndSubnormalValuesWithRowScales() throws {
        try Device.withDefaultDevice(.cpu) {
            let weight = MLXArray([UInt8(0x38), 0xC0, 0x01, 0x7E], [2, 2])
            let decoded = try NemotronModelOptWeights.decodeFP8(weight, scale: MLXArray([Float(2), 0.5]))
            XCTAssertEqual(decoded.dtype, .bfloat16)
            XCTAssertEqual(decoded.asType(.float32).asArray(Float.self), [2, -4, 1 / 1024, 224])
        }
    }

    func testFP8WeightRejectsMismatchedScales() throws {
        try Device.withDefaultDevice(.cpu) {
            let weight = MLXArray([UInt8(0x38), 0x38, 0x38, 0x38], [2, 2])
            XCTAssertThrowsError(try NemotronModelOptWeights.decodeFP8(
                weight, scale: MLXArray([Float(1), 1, 1])))
        }
    }

    func testPromptIncludesVocabularyAndAudioSlot() {
        let prompt = NemotronTranscribeModel.prompt(
            language: "en", context: "Luna, wrestling", audioToken: "<|audio|>")
        XCTAssertTrue(prompt.contains("The spoken language is en."))
        XCTAssertTrue(prompt.contains("Contextual vocabulary: Luna, wrestling"))
        XCTAssertEqual(prompt.components(separatedBy: "<|audio|>").count, 2)
        XCTAssertTrue(prompt.hasSuffix("<|im_start|>assistant\n<think></think>"))
    }

    private func checkpoint(layer: String = "mamba", quantization: String = "MIXED_PRECISION") -> Data {
        Data("""
        {
          "model_type": "nemo_speechlm",
          "quantization_config": {"quant_algo": "\(quantization)"},
          "llm_config": {
            "model_type": "nemotron_h",
            "vocab_size": 1024, "hidden_size": 64,
            "num_attention_heads": 4, "num_key_value_heads": 2,
            "mamba_num_heads": 8, "mamba_head_dim": 8,
            "ssm_state_size": 16, "conv_kernel": 4, "n_groups": 1,
            "intermediate_size": 64, "moe_intermediate_size": 64,
            "moe_shared_expert_intermediate_size": 64, "n_routed_experts": 4,
            "num_experts_per_tok": 2,
            "layers_block_type": ["\(layer)", "moe", "attention", "mlp"],
            "time_step_limit": [0.001, {"__float__": "Infinity"}]
          },
          "perception": {
            "preprocessor": {},
            "output_dim": 64,
            "modality_adapter": {"_target_": "IdentityConnector"}
          },
          "pe_encoder_config": {
            "asr_encoder_cfg": {},
            "speaker_feature_config_version": 1,
            "speaker_activity_threshold": 0.5,
            "diarization_model_cfg": {
              "high_resolution": true,
              "encoder": {"d_model": 512, "n_heads": 8},
              "preprocessor": {},
              "sortformer_modules": {}
            }
          }
        }
        """.utf8)
    }
}
