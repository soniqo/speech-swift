import MLX
import XCTest
@testable import AudioCommon
@testable import Qwen3ASR

final class HotwordMatcherTests: XCTestCase {
    // One synthetic token per word so the tests isolate the matcher from BPE.
    private let new = 1, york = 2, city = 3, times = 4, marathon = 5, unrelated = 6

    private func logits(_ bonuses: [Int: Float] = [:]) -> [Float] {
        var scores = [Float](repeating: -1, count: 7)
        for (token, bonus) in bonuses { scores[token] += bonus }
        return scores
    }

    func testCompletedPhraseRetainsLongerAndSuffixContinuations() {
        var cursor = HotwordTrie(patterns: [
            ([new, york], 5), ([new, york, city], 2),
            ([york, times], 3), ([york, times, marathon], 1),
        ]).makeCursor()
        cursor.advance(token: new)
        var scores = logits()
        cursor.apply(to: &scores)
        XCTAssertEqual(scores, logits([new: 5, york: 5]))

        cursor.advance(token: york)
        scores = logits()
        cursor.apply(to: &scores)
        XCTAssertEqual(scores, logits([new: 5, york: 3, city: 2, times: 3]))

        cursor.advance(token: times)
        scores = logits()
        cursor.apply(to: &scores)
        XCTAssertEqual(scores, logits([new: 5, york: 3, marathon: 1]))

        cursor.advance(token: marathon)
        scores = logits()
        cursor.apply(to: &scores)
        XCTAssertEqual(scores, logits([new: 5, york: 3]))
    }

    func testStrongestBonusAppliesOnceAndLongestPathSurvivesInEitherOrder() {
        let patterns: [([Int], Float)] = [
            ([new, york, city, marathon], 2), ([york, city], 4), ([york, city], 3), ([city], 1),
        ]
        for order in [patterns, Array(patterns.reversed())] {
            var cursor = HotwordTrie(patterns: order).makeCursor()
            cursor.advance(token: new)
            cursor.advance(token: york)
            var scores = logits()
            cursor.apply(to: &scores)
            XCTAssertEqual(scores[city], 3) // Only the +4 suffix bonus on a -1 logit.

            cursor.advance(token: city)
            scores = logits()
            cursor.apply(to: &scores)
            XCTAssertEqual(scores[marathon], 1) // The longer path still gets +2.
        }
    }

    func testMismatchDropsStaleBonusAndCanStartAnotherPhraseImmediately() {
        var cursor = HotwordTrie(patterns: [([new, york, city], 2), ([times, marathon], 3)]).makeCursor()
        cursor.advance(token: new)
        cursor.advance(token: unrelated)
        var scores = logits()
        cursor.apply(to: &scores)
        XCTAssertEqual(scores, logits([new: 2, times: 3]))

        cursor.advance(token: new)
        cursor.advance(token: times)
        scores = logits()
        cursor.apply(to: &scores)
        XCTAssertEqual(scores, logits([new: 2, times: 3, marathon: 3]))
    }

    func testCursorsDoNotShareProgress() {
        let trie = HotwordTrie(patterns: [([new, york], 2)])
        var first = trie.makeCursor()
        let second = trie.makeCursor()
        first.advance(token: new)
        var a = logits(), b = logits()
        first.apply(to: &a)
        second.apply(to: &b)
        XCTAssertEqual(a, logits([new: 2, york: 2]))
        XCTAssertEqual(b, logits([new: 2]))
    }

    func testEmptyAndInvalidPhrasesLeaveGreedyPathEnabled() {
        let empty = HotwordSet(phrases: [
            .init("   "), .init("zero", score: 0), .init("negative", score: -1),
            .init("nan", score: .nan), .init("infinite", score: .infinity),
        ])
        XCTAssertTrue(empty.phrases.isEmpty)
        XCTAssertTrue(Qwen3ASRModel.isGreedyFastPath(.init(hotwords: empty)))
        XCTAssertNil(empty.makeCursor(tokenizer: Qwen3Tokenizer()))

        let set = HotwordSet(phrases: [.init(" New York ")])
        let options = Qwen3DecodingOptions(hotwords: set)
        XCTAssertFalse(Qwen3ASRModel.isGreedyFastPath(options))
        XCTAssertEqual(options.adaptedFor(audioDurationSeconds: 20).hotwords?.phrases.first?.text, "New York")
    }

    func testIncompleteVocabularyCannotPromotePartOfAPhrase() {
        let tokenizer = Qwen3Tokenizer(idToToken: [1: "A", 2: "B"])
        let set = HotwordSet(phrases: [.init("ABC")])
        XCTAssertNil(set.makeCursor(tokenizer: tokenizer))
    }

    func testReusingSetOnAnotherTokenizerRebuildsTokenIDs() throws {
        let first = Qwen3Tokenizer(idToToken: [1: "A", 2: "B"])
        let second = Qwen3Tokenizer(idToToken: [3: "A", 4: "B"])
        let set = HotwordSet(phrases: [.init("AB")])
        var firstCursor = try XCTUnwrap(set.makeCursor(tokenizer: first))
        var secondCursor = try XCTUnwrap(set.makeCursor(tokenizer: second))
        firstCursor.advance(token: 1)
        secondCursor.advance(token: 3)
        var a = logits(), b = logits()
        firstCursor.apply(to: &a)
        secondCursor.apply(to: &b)
        XCTAssertEqual(a, logits([1: 2, 2: 2]))
        XCTAssertEqual(b, logits([3: 2, 4: 2]))
    }

    func testPhraseBiasCanChangeSelectionButCannotOverrideNgramMask() {
        let cursor = HotwordTrie(patterns: [([2], 3), ([99], 10)]).makeCursor()
        let logits = MLXArray([Float(0), 2, 1], [1, 1, 3])
        func pick(_ n: Int) -> Int32 {
            Qwen3ASRModel.pickNextToken(
                logits: logits, generatedSoFar: [2], options: .init(noRepeatNgramSize: n),
                hotwordCursor: cursor)
        }
        XCTAssertEqual(pick(0), 2)
        XCTAssertEqual(pick(1), 1)
    }
}
