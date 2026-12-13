import AudioCommon
import Foundation
import NemotronTranscribeASR
import XCTest

final class E2ENemotronTranscribeTests: XCTestCase {
    func testTranscribesEnglishFleurs() async throws {
        guard let directory = ProcessInfo.processInfo.environment["NEMOTRON_TRANSCRIBE_MODEL_DIR"] else {
            throw XCTSkip("Set NEMOTRON_TRANSCRIBE_MODEL_DIR to a local Nemotron Transcribe NVFP4 bundle")
        }
        let audioURL = URL(fileURLWithPath: #filePath).deletingLastPathComponent()
            .deletingLastPathComponent().appendingPathComponent("OmnilingualASRTests/Resources/fleurs_en.wav")
        let audio = try AudioFileLoader.load(url: audioURL, targetSampleRate: 16_000)
        let model = try await NemotronTranscribeModel.load(from: URL(fileURLWithPath: directory, isDirectory: true))
        let result = try model.transcribeText(audio: audio, sampleRate: 16_000, maxTokens: 64)
        print("Nemotron 3.5 Transcribe: \(result)")
        // The FLEURS reference is "Fellow wrestlers also paid tribute to Luna."
        let words = Set(result.lowercased().split { !$0.isLetter })
        XCTAssertTrue(["wrestlers", "tribute", "luna"].allSatisfy(words.contains), result)
    }
}
