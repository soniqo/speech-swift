import AudioCommon
import Foundation
import XCTest
@testable import CohereTranscribeASR

final class E2ECohereTranscribeV2Tests: XCTestCase {
    func testTranscribesKnownSpeechInVerbatimAndCleanModes() async throws {
        let bundle = ProcessInfo.processInfo.environment["COHERE_V2_MODEL_PATH"]
            ?? CohereTranscribeV2Variant.nano.modelId
        let fixture = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .appendingPathComponent("Qwen3ASRTests/Resources/test_audio.wav")
        let (audio, rate) = try AudioFileLoader.loadWAV(url: fixture)
        let model = try await CohereTranscribeV2Model.load(bundle)
        let verbatim = model.transcribe(audio: audio, sampleRate: rate, language: "en")
        let clean = model.transcribe(audio: audio, sampleRate: rate, mode: .clean)

        for text in [verbatim, clean] {
            let expected = ["guarantee", "replacement", "shipped", "tomorrow"]
            XCTAssertGreaterThanOrEqual(expected.filter(text.lowercased().contains).count, 3, text)
        }
        var firstTokenCount = 0
        let observed = model.transcribe(
            audio: audio, sampleRate: rate, language: "en", mode: .verbatim, maxTokens: 512,
            firstToken: { firstTokenCount += 1 })
        XCTAssertEqual(observed, verbatim)
        XCTAssertEqual(firstTokenCount, 1)
        XCTAssertEqual(model.transcribe(audio: [], sampleRate: rate, language: nil), "")
    }
}
