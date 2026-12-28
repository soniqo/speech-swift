import Foundation
import XCTest
@testable import CohereTranscribeASR

final class CohereTranscribeV2Tests: XCTestCase {
    func testPromptUsesReleasedProcessorConfig() throws {
        let processor = try CohereV2ProcessorConfig.decode(Data(
            """
            {
                "feature_extractor": {
                    "sampling_rate": 16000, "n_fft": 512, "win_length": 400, "hop_length": 160,
                    "feature_size": 128, "max_audio_clip_s": 35, "overlap_chunk_second": 5
                },
                "prompt_template": [
                    "▁", "<|startofcontext|>", "<|startoftranscript|>", "<|pnc|>",
                    "<|{transcript_mode}|>", "<|{language}|>"
                ],
                "prompt_slots": {"language": {"values": ["en", "de"], "default": null, "auto": "unklang"}}
            }
            """.utf8))

        XCTAssertEqual(processor.featureExtractor.nFft, 512)
        XCTAssertEqual(processor.featureExtractor.maxAudioClipS, 35)
        XCTAssertEqual(processor.prompt(language: "DE-DE", mode: .clean), [
            "▁", "<|startofcontext|>", "<|startoftranscript|>", "<|pnc|>", "<|clean|>", "<|de|>",
        ])
        XCTAssertEqual(processor.prompt(language: nil, mode: .verbatim).suffix(2), [
            "<|verbatim|>", "<|unklang|>",
        ])
        XCTAssertEqual(processor.prompt(language: "English", mode: .verbatim).last, "<|en|>")
    }

    func testV2SelectionRecognizesBothReleasedVariantsAndDetectsLocalBundles() throws {
        XCTAssertTrue(CohereTranscribeV2Model.isV2Checkpoint(CohereTranscribeV2Variant.full.modelId))
        XCTAssertTrue(CohereTranscribeV2Model.isV2Checkpoint(CohereTranscribeV2Variant.nano.modelId))
        XCTAssertTrue(CohereTranscribeV2Model.isV2Checkpoint("aufklarer/Cohere-Transcribe-2-2B-MLX-8bit"))
        XCTAssertTrue(CohereTranscribeV2Model.isV2Checkpoint("aufklarer/Cohere-Transcribe-2-Nano-MLX-8bit"))
        XCTAssertFalse(CohereTranscribeV2Model.isV2Checkpoint(CohereTranscribeModel.defaultModelId))

        let directory = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: false)
        defer { try? FileManager.default.removeItem(at: directory) }
        let config = directory.appendingPathComponent("config.json")
        try Data(#"{"model_type":"cohere_asr_v2"}"#.utf8).write(to: config)
        XCTAssertTrue(CohereTranscribeV2Model.isV2Checkpoint(directory.path))
        try Data(#"{"model_type":"cohere_asr"}"#.utf8).write(to: config)
        XCTAssertFalse(CohereTranscribeV2Model.isV2Checkpoint(directory.path))
    }
}
