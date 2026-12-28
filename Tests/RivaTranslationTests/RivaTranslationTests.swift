import Foundation
import XCTest
@testable import RivaTranslation

final class RivaTranslationTests: XCTestCase {
    func testRegionalCodesAndPromptMessages() throws {
        let request = try RivaTranslationRequest(
            "  The train is late.\n", source: " EN ", target: "pt_PT", maxTokens: 32)
        XCTAssertEqual(request.messages, [
            ["role": "system", "content": "en-pt-pt"],
            ["role": "user", "content": "The train is late."],
        ])

        let reverse = try RivaTranslationRequest(
            "門開著。", source: "zh-TW", target: "en", maxTokens: 32)
        XCTAssertEqual(reverse.pair, "zh-tw-en")
    }

    func testRejectsUnsupportedDirectionsAndTokenLimits() throws {
        for (source, target) in [("de", "fr"), ("en", "en"), ("pt-pt", "en"), ("en-de", "en")] {
            XCTAssertThrowsError(try RivaTranslationRequest(
                "Hello", source: source, target: target, maxTokens: 32)) { error in
                XCTAssertEqual(
                    error as? RivaTranslationError,
                    .unsupportedLanguagePair(source: source, target: target))
            }
        }
        XCTAssertThrowsError(try RivaTranslationRequest(
            "Hello", source: "en", target: "de", maxTokens: 0)) { error in
            XCTAssertEqual(error as? RivaTranslationError, .invalidMaxTokens)
        }
    }

    func testGenerationFitsContextAfterAccountingForThePrompt() throws {
        let request = try RivaTranslationRequest(
            "Hello", source: "en", target: "de", maxTokens: 64)
        XCTAssertEqual(try request.generationLimit(promptTokens: 30, contextLength: 8192), 64)
        XCTAssertEqual(try request.generationLimit(promptTokens: 8190, contextLength: 8192), 2)
        XCTAssertThrowsError(try request.generationLimit(
            promptTokens: 8192, contextLength: 8192)) { error in
            XCTAssertEqual(
                error as? RivaTranslationError,
                .contextLimitExceeded(promptTokens: 8192, contextLength: 8192))
        }
    }

    func testLoadsMistralContextLength() throws {
        let decoder = JSONDecoder()
        let config = try decoder.decode(RivaModelConfiguration.self, from: Data(
            #"{"model_type":"mistral","max_position_embeddings":8192}"#.utf8))
        XCTAssertEqual(try config.validatedContextLength(), 8192)

        let wrongType = try decoder.decode(RivaModelConfiguration.self, from: Data(
            #"{"model_type":"llama","max_position_embeddings":8192}"#.utf8))
        XCTAssertThrowsError(try wrongType.validatedContextLength()) { error in
            XCTAssertEqual(error as? RivaTranslationError, .invalidModelConfiguration)
        }
    }
}
