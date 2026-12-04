import AudioCommon
import Foundation
import Qwen3ASR
import XCTest

final class E2EQwen3ASRNestedBundleTests: XCTestCase {
    func testOrukCachedBundleTranscribesOffline() async throws {
        let id = Qwen3ASRModel.orukFourier2BModelId
        let subfolder = Qwen3ASRModel.orukFourier2BSubfolder
        let directory = try HuggingFaceDownloader.getCacheDirectory(for: id)
        _ = try await HuggingFaceDownloader.downloadWeights(
            modelId: id, to: directory, subfolder: subfolder,
            requiredFiles: ["config.json", "vocab.json"],
            additionalFiles: ["merges.txt", "tokenizer_config.json"])

        let model = try await Qwen3ASRModel.fromPretrained(
            modelId: id, subfolder: subfolder, cacheDir: directory, offlineMode: true)
        XCTAssertEqual(model.audioEncoder.layers.count, 24)
        XCTAssertEqual(model.textConfig.bits, 8)
        let fixture = try XCTUnwrap(Bundle.module.url(forResource: "test_audio", withExtension: "wav"))
        let audio = try AudioFileLoader.load(url: fixture, targetSampleRate: 16_000)
        let text = model.transcribe(audio: audio, sampleRate: 16_000, language: "English")
        XCTAssertEqual(text.lowercased().trimmingCharacters(in: .punctuationCharacters),
                       "can you guarantee that the replacement part will be shipped tomorrow")
    }
}
