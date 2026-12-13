import MLX
import XCTest
@testable import Qwen3ASR

final class Qwen3ContextPrefixTests: XCTestCase {
    private func shared(_ first: [Int32], _ second: [Int32]) -> Int {
        Qwen3ContextPrefix.sharedTokenCount(first[...], second[...])
    }

    func testSharedTokenCountStopsAtTheFirstDifference() {
        XCTAssertEqual(shared([1, 2, 3], [1, 2, 3]), 3)
        XCTAssertEqual(shared([1, 2, 3], [1, 2, 3, 4]), 3)
        XCTAssertEqual(shared([1, 2, 9], [1, 2, 3, 4]), 2)
        XCTAssertEqual(shared([9, 2, 3], [1, 2, 3]), 0)
        XCTAssertEqual(shared([], [1]), 0)
    }

    private func makeDecoder() -> QuantizedTextModel {
        var config = TextDecoderConfig()
        config.hiddenSize = 64
        config.intermediateSize = 64
        config.numLayers = 0
        return QuantizedTextModel(config: config)
    }

    private func makePrefix(_ tokenIds: [Int32], decoder: QuantizedTextModel) -> Qwen3ContextPrefix {
        let state = MLXArray.zeros([1, 2, tokenIds.count, 4])
        return Qwen3ContextPrefix(tokenIds: tokenIds, layerCaches: [(state, state)], decoder: decoder)
    }

    func testReusableStateIsCutToTheSharedTokens() throws {
        let decoder = makeDecoder()
        let tokenIds = [Int32](0..<50)
        let prefix = makePrefix(tokenIds, decoder: decoder)

        let whole = try XCTUnwrap(
            prefix.reusableState(textBeforeAudio: tokenIds[...], tokenCountWithAudio: 200, decoder: decoder))
        XCTAssertEqual(whole.tokenCount, 50)
        XCTAssertEqual(whole.layerCaches[0].0.shape, [1, 2, 50, 4])

        let partial = try XCTUnwrap(
            prefix.reusableState(
                textBeforeAudio: tokenIds[..<40] + [90, 91], tokenCountWithAudio: 200, decoder: decoder))
        XCTAssertEqual(partial.tokenCount, 40)
        XCTAssertEqual(partial.layerCaches[0].0.shape, [1, 2, 40, 4])
        XCTAssertEqual(partial.layerCaches[0].1.shape, [1, 2, 40, 4])
    }

    func testPrefixIsIgnoredWhenNothingMatchesOrTheModelDiffers() {
        let decoder = makeDecoder()
        let tokenIds = [Int32](0..<50)
        let prefix = makePrefix(tokenIds, decoder: decoder)

        XCTAssertNil(
            prefix.reusableState(textBeforeAudio: [90, 1, 2], tokenCountWithAudio: 200, decoder: decoder))
        XCTAssertNil(
            prefix.reusableState(
                textBeforeAudio: tokenIds[...], tokenCountWithAudio: 200, decoder: makeDecoder()))
    }

    private func reusedTokenCount(matchingTokens: Int, tokenCountWithAudio: Int) -> Int? {
        let decoder = makeDecoder()
        let tokenIds = [Int32](0..<50)
        return makePrefix(tokenIds, decoder: decoder).reusableState(
            textBeforeAudio: tokenIds[..<matchingTokens] + [90], tokenCountWithAudio: tokenCountWithAudio,
            decoder: decoder
        )?.tokenCount
    }

    func testPrefixIsIgnoredWhenTooFewTokensMatch() {
        XCTAssertNil(reusedTokenCount(matchingTokens: 32, tokenCountWithAudio: 200))
        XCTAssertEqual(reusedTokenCount(matchingTokens: 33, tokenCountWithAudio: 200), 33)
    }

    func testShortAudioReusesFewerTokensToKeepEnoughToCompute() {
        XCTAssertEqual(reusedTokenCount(matchingTokens: 50, tokenCountWithAudio: 83), 50)
        XCTAssertEqual(reusedTokenCount(matchingTokens: 50, tokenCountWithAudio: 70), 37)
        XCTAssertNil(reusedTokenCount(matchingTokens: 50, tokenCountWithAudio: 65))
    }

    func testPrefixDoesNotKeepTheDecoderAlive() {
        var decoder: QuantizedTextModel? = makeDecoder()
        weak var released = decoder
        let prefix = makePrefix([1], decoder: decoder!)
        decoder = nil
        XCTAssertNil(released)
        XCTAssertGreaterThan(prefix.byteCount, 0)
    }

    func testOptionsCarryThePrefixThroughLongInputEscalation() {
        let decoder = makeDecoder()
        let options = Qwen3DecodingOptions(contextPrefix: makePrefix([1, 2], decoder: decoder))
        let adapted = options.adaptedFor(audioDurationSeconds: 60)
        XCTAssertEqual(adapted.noRepeatNgramSize, 3)
        XCTAssertEqual(adapted.contextPrefix?.tokenIds, [1, 2])
        XCTAssertNil(Qwen3DecodingOptions().contextPrefix)
    }
}
