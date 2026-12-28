import AudioCommon
import XCTest
import Qwen3ASR

final class E2EHotwordTests: XCTestCase {
    func testLongerPhraseKeepsItsBiasAfterTheShorterPhraseMatches() async throws {
        let model = try await Qwen3ASRModel.fromPretrained()
        let url = try XCTUnwrap(Bundle.module.url(forResource: "test_audio", withExtension: "wav"))
        let (samples, rate) = try AudioFileLoader.loadWAV(url: url)
        let short = Array(samples.prefix(10 * rate))

        // Deliberately exaggerate the bonus so the casing change is observable.
        // " Part" has no independent bonus at the root of the trie.
        let words = HotwordSet(phrases: [
            .init("replacement"), .init("replacement Part", score: 12),
        ])
        let baseline = model.transcribe(audio: short, sampleRate: rate)
        XCTAssertTrue(baseline.contains("replacement part"))
        let biased = model.transcribe(audio: short, sampleRate: rate, hotwords: words)
        XCTAssertTrue(biased.contains("replacement Part"), biased)

        // The full 20-second clip also exercises automatic n-gram blocking.
        let options = Qwen3DecodingOptions(hotwords: words)
        let long = try model.transcribeCheckingCancellation(audio: samples, sampleRate: rate, options: options)
        XCTAssertTrue(long.contains("replacement Part"), long)
        let batch = model.transcribeBatch(audios: [short, samples], sampleRate: rate, options: options)
        XCTAssertEqual(batch, [biased, long])

        let empty = HotwordSet(phrases: [])
        XCTAssertEqual(model.transcribe(audio: short, sampleRate: rate, hotwords: empty), baseline)
        XCTAssertEqual(model.transcribe(audio: short, sampleRate: rate), baseline)
    }
}
