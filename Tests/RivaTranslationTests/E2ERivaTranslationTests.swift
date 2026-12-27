import AudioCommon
import Foundation
import MLX
import XCTest
@testable import RivaTranslation

final class E2ERivaTranslationTests: XCTestCase {
    func testGreedyTranslationInBothDirections() async throws {
        let cacheLimit = Memory.cacheLimit
        let translator: RivaTranslator
        if let directory = ProcessInfo.processInfo.environment["RIVA_MODEL_DIR"] {
            translator = try await RivaTranslator.load(from: URL(fileURLWithPath: directory))
        } else {
            translator = try await RivaTranslator.fromPretrained()
        }

        XCTAssertEqual(translator.contextLength, 8192)
        XCTAssertEqual(Memory.cacheLimit, cacheLimit)
        let german = try await translator.translate("The door is open.", from: "en", to: "de", maxTokens: 64)
        let english = try await translator.translate("La porte est ouverte.", from: "fr", to: "en", maxTokens: 64)
        XCTAssertEqual(german, "Die Tür ist offen.")
        XCTAssertEqual(english, "The door is open.")
        XCTAssertEqual(Memory.cacheLimit, cacheLimit)
        let empty = try await translator.translate(" \n", from: "en", to: "de")
        XCTAssertEqual(empty, "")
    }

    func testPromptTokensMatchTheStandaloneNvidiaTemplate() async throws {
        let directory: URL
        if let local = ProcessInfo.processInfo.environment["RIVA_MODEL_DIR"] {
            directory = URL(fileURLWithPath: local)
        } else {
            let modelId = RivaTranslator.defaultModelId
            directory = try HuggingFaceDownloader.getCacheDirectory(for: modelId)
            try await HuggingFaceDownloader.downloadFiles(
                modelId: modelId, to: directory,
                files: ["config.json", "tokenizer.json", "tokenizer_config.json", "chat_template.jinja"])
        }
        let template = try String(
            contentsOf: directory.appendingPathComponent("chat_template.jinja"), encoding: .utf8)
        let tokenizer = try await RivaTokenizerLoader(chatTemplate: template).load(from: directory)

        // Token IDs from transformers 5.14.0 with the released tokenizer and standalone template.
        let samples: [(String, String, String, [Int])] = [
            ("en", "de", "The door is open.", [
                1, 6775, 1010, 2, 1010, 1, 4019, 1010, 72677, 1593, 2203, 8863, 1058, 1531,
                5433, 1395, 3432, 1046, 2, 1010, 1, 102897, 1010,
            ]),
            ("en", "pt", "The train is late.", [
                1, 6775, 1010, 2, 1010, 1, 4019, 1010, 72677, 1593, 2203, 45020, 36921, 1058,
                1531, 10018, 1395, 7276, 1046, 2, 1010, 1, 102897, 1010,
            ]),
            ("en", "pt-PT", "The train is late.", [
                1, 6775, 1010, 2, 1010, 1, 4019, 1010, 72677, 1593, 2203, 9298, 36921, 1058,
                1531, 10018, 1395, 7276, 1046, 2, 1010, 1, 102897, 1010,
            ]),
            ("zh-TW", "en", "門開著。🌱", [
                1, 6775, 1010, 2, 1010, 1, 4019, 1010, 72677, 1593, 2203, 7846, 1058, 1032,
                44424, 11674, 30438, 1320, 1240, 1159, 1140, 1177, 2, 1010, 1, 102897, 1010,
            ]),
        ]
        for (source, target, text, expected) in samples {
            let request = try RivaTranslationRequest(text, source: source, target: target, maxTokens: 64)
            XCTAssertEqual(try tokenizer.applyChatTemplate(messages: request.messages), expected, request.pair)
        }
    }
}
