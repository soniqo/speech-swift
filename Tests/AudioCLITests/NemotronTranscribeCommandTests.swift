import ArgumentParser
import XCTest
@testable import AudioCLILib

final class NemotronTranscribeCommandTests: XCTestCase {
    func testParsesOfflineEngineWithLocalCheckpoint() throws {
        let command = try XCTUnwrap(try AudioCLI.parseAsRoot([
            "transcribe", "recording.wav", "--engine", "nemotron-transcribe",
            "--model", "/models/nemotron-transcribe",
        ]) as? TranscribeCommand)
        XCTAssertEqual(command.engine, "nemotron-transcribe")
        XCTAssertEqual(command.model, "/models/nemotron-transcribe")
        XCTAssertFalse(command.stream)
    }

    func testRejectsStreamingWithOfflineEngine() {
        XCTAssertThrowsError(try AudioCLI.parseAsRoot([
            "transcribe", "recording.wav", "--engine", "nemotron-transcribe", "--stream",
        ])) { error in
            XCTAssertEqual(AudioCLI.exitCode(for: error), .validationFailure)
            XCTAssertTrue(AudioCLI.message(for: error).contains(
                "--stream is not supported by the nemotron-transcribe engine"))
        }
    }
}
