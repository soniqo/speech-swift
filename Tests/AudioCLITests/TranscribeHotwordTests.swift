import ArgumentParser
import Foundation
import XCTest
@testable import AudioCLILib

final class TranscribeHotwordTests: XCTestCase {
    private let file = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)

    override func tearDown() {
        try? FileManager.default.removeItem(at: file)
        super.tearDown()
    }

    func testNoHotwordsKeepsExistingModes() throws {
        for args in [[], ["--stream"], ["--engine", "whisper"]] {
            let command = try TranscribeCommand.parse(["speech.wav"] + args)
            XCTAssertNil(try command.loadHotwords())
        }
    }

    func testInlinePhrasesUseDefaultScoreAndPreserveContext() throws {
        let command = try TranscribeCommand.parse([
            "speech.wav", "--context", "Places", "--hotwords", " New York, New York City  ",
        ])
        let words = try XCTUnwrap(command.loadHotwords())
        XCTAssertEqual(command.context, "Places")
        XCTAssertEqual(words.phrases.map { $0.text }, ["New York", "New York City"])
        XCTAssertEqual(words.phrases.map { $0.score }, [2, 2])
    }

    func testUTF8FileAloneAndCombinedWithInlinePhrases() throws {
        try Data("  Aufklärer  \r\n\t\r\nTopic: 東京:1.5\r\n".utf8).write(to: file)
        let args = ["speech.wav", "--engine", "qwen3", "--hotwords-file", file.path]
        let fromFile = try XCTUnwrap(TranscribeCommand.parse(args).loadHotwords())
        XCTAssertEqual(fromFile.phrases.map { $0.text }, ["Aufklärer", "Topic: 東京"])
        XCTAssertEqual(fromFile.phrases.map { $0.score }, [2, 1.5])

        let merged = try XCTUnwrap(TranscribeCommand.parse(args + ["--hotwords", "York"]).loadHotwords())
        XCTAssertEqual(merged.phrases.map { $0.text }, ["York", "Aufklärer", "Topic: 東京"])
        XCTAssertEqual(merged.phrases.map { $0.score }, [2, 2, 1.5])
    }

    func testEmptyListsAreRejected() throws {
        try Data(" \n\t\n".utf8).write(to: file)
        for args in [["--hotwords", " , , "], ["--hotwords-file", file.path]] {
            let command = try TranscribeCommand.parse(["speech.wav"] + args)
            XCTAssertThrowsError(try command.loadHotwords()) { error in
                XCTAssertEqual(TranscribeCommand.message(for: error), "Provide at least one hotword.")
            }
        }
    }

    func testMalformedFileEntryReportsPhysicalLineNumber() throws {
        let command = try TranscribeCommand.parse(["speech.wav", "--hotwords-file", file.path])
        for entry in ["York:bad", "York:", "York:NaN", "York:Inf", "York:0", "York:-1", ":2"] {
            try Data("Valid\r\n\r\n\(entry)\r\n".utf8).write(to: file)
            XCTAssertThrowsError(try command.loadHotwords(), entry) { error in
                XCTAssertEqual(TranscribeCommand.message(for: error),
                               "Expected a phrase with an optional positive score on line 3 of \(file.path).")
            }
        }
    }

    func testMissingFileDirectoryAndInvalidUTF8AreRejected() throws {
        try Data([0xff, 0x80]).write(to: file)
        let directory = file.deletingLastPathComponent()
        for path in [file.path + ".missing", directory.path, file.path] {
            let command = try TranscribeCommand.parse(["speech.wav", "--hotwords-file", path])
            XCTAssertThrowsError(try command.loadHotwords()) { error in
                XCTAssertEqual(TranscribeCommand.message(for: error),
                               "Cannot read hotwords as UTF-8 from \(path).")
            }
        }
    }

    func testUnsupportedModesRejectEitherFlagBeforeReadingFiles() {
        for mode in [["--stream"], ["--engine", "whisper"], ["--engine", "qwen3-coreml"],
                     ["--engine", "qwen3-coreml-full"]] {
            for args in [["--hotwords", "New York"], ["--hotwords-file", file.path]] {
                XCTAssertThrowsError(try TranscribeCommand.parse(["speech.wav"] + mode + args)) { error in
                    XCTAssertEqual(TranscribeCommand.message(for: error),
                                   "Hotwords require --engine qwen3 without --stream.")
                }
            }
        }
    }
}
