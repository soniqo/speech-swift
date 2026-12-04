import XCTest
@testable import KokoroTTS

final class KokoroPhonemeTokenizationTests: XCTestCase {
    private let phonemizer = KokoroPhonemizer(vocab: [
        "\u{0303}": 17, "a": 43, "b": 44, "c": 45, "i": 51, "m": 55, "n": 56,
        "r": 60, "u": 63, "ɐ": 70, "ɔ": 76, "ç": 78, "ʊ": 135, "ˈ": 156, "ː": 158,
    ])

    func testSupportedCombiningMarksAreSeparateTokens() {
        phonemizer.addPronunciations(["bonbon": "bɔ\u{0303}bɔ\u{0303}", "nasalvowel": "a\u{0303}"])
        XCTAssertEqual(tokenBody("bonbon"), [44, 76, 17, 44, 76, 17])
        XCTAssertEqual(tokenBody("nasalvowel"), [43, 17])
        XCTAssertEqual(tokenBody("bon", language: "fr"), [44, 156, 76, 17])
        XCTAssertEqual(tokenBody("não", language: "pt"), [56, 156, 70, 17, 135, 17])
    }

    func testCanonicallyEquivalentPronunciationsUseTheSameToken() {
        phonemizer.addPronunciations(["composed": "içi", "decomposed": "ic\u{0327}i"])
        XCTAssertEqual(tokenBody("composed"), [51, 78, 51])
        XCTAssertEqual(tokenBody("decomposed"), [51, 78, 51])
    }

    func testClustersWithUnsupportedScalarsAreSkipped() {
        phonemizer.addPronunciations(["unknownmarks": "im\u{0310}r\u{0325}n\u{0304}u"])
        XCTAssertEqual(tokenBody("unknownmarks"), [51, 63])
    }

    func testHindiFallbackNasalizesTheVowelBeforeItsLengthMark() {
        XCTAssertEqual(tokenBody("हूँ", language: "hi"), [63, 17, 158])
        XCTAssertEqual(tokenBody("हूं", language: "hi"), [63, 17, 158])
        XCTAssertEqual(tokenBody("हाँ", language: "hi"), [43, 17, 158])
        XCTAssertEqual(tokenBody("हां", language: "hi"), [43, 17, 158])
    }

    private func tokenBody(_ text: String, language: String = "en") -> [Int] {
        Array(phonemizer.tokenize(text, language: language).dropFirst().dropLast())
    }
}
