#if os(macOS)
import AudioCommon
import AVFoundation
import XCTest
@testable import SpeechDemo

private final class EnergyVAD: StreamingVADProvider {
    let inputSampleRate = 16_000
    let chunkSize = 512
    func processChunk(_ samples: [Float]) -> Float {
        samples.contains { abs($0) > 0.001 } ? 0.9 : 0
    }
    func resetState() {}
}

private final class EchoRecognizer: SpeechRecognitionModel {
    let inputSampleRate = 16_000
    func transcribe(audio: [Float], sampleRate: Int, language: String?) -> String {
        audio.contains { $0 > 0.5 } ? "second" : "first"
    }
}

private final class EchoSynthesizer: SpeechGenerationModel {
    let sampleRate = 24_000
    func generate(text: String, language: String?) async throws -> [Float] {
        [Float](repeating: 0.1, count: sampleRate)
    }
}

final class EchoSessionTests: XCTestCase {
    @MainActor
    func testStoppedSessionCannotChangeTheNextSession() async {
        let demo = EchoViewModel(debugDirectory: nil)
        let push = demo.startSession(stt: EchoRecognizer(), tts: EchoSynthesizer(), vad: EnergyVAD())
        // Queue a speech-start event and restart before the main queue processes it.
        for _ in 0..<32 { push([Float](repeating: 0.3, count: 512)) }
        demo.stopPipeline()
        _ = demo.startSession(stt: EchoRecognizer(), tts: EchoSynthesizer(), vad: EnergyVAD())
        defer { demo.stopPipeline() }
        await drainMainQueue()
        XCTAssertEqual(demo.pipelineState, "listening")
        XCTAssertFalse(demo.log.contains("[VAD] Speech started"))
    }

    /// Run the demo's pipeline and player with synthetic input and no audio devices.
    @MainActor
    func testTwoRepliesWithDelayedSpeakerFeedback() async throws {
        let engine = AVAudioEngine()
        let format = try XCTUnwrap(AVAudioFormat(standardFormatWithSampleRate: 24_000, channels: 1))
        try engine.enableManualRenderingMode(.offline, format: format, maximumFrameCount: 768)
        let player = StreamingAudioPlayer()
        player.attach(to: engine, format: format)
        try engine.start()
        let demo = EchoViewModel(player: player, debugDirectory: nil)
        let push = demo.startSession(stt: EchoRecognizer(), tts: EchoSynthesizer(), vad: EnergyVAD())
        defer {
            player.detach(from: engine)
            engine.stop()
            demo.stopPipeline()
        }

        let buffer = try XCTUnwrap(AVAudioPCMBuffer(pcmFormat: format, frameCapacity: 768))
        let silence = [Float](repeating: 0, count: 512)
        for turn in 1...2 {
            let speech = [Float](repeating: 0.3 * Float(turn), count: 512)
            // The input tap runs off the main actor in the app.
            await Task.detached {
                for _ in 0..<32 { push(speech) }
                for _ in 0..<27 { push(silence) }
            }.value
            try await waitFor { demo.log.filter { $0 == "[TTS] Done" }.count == turn }
            XCTAssertEqual(demo.lastTranscription, turn == 1 ? "first" : "second")
            XCTAssertGreaterThan(player.totalWrittenSamples, 0)

            // Render 32 ms blocks at 24 kHz. Feed them back at 16 kHz with a
            // 64 ms delay so speaker leakage straddles the playback boundary.
            var delayed = [silence, silence]
            var audibleBlocks = 0
            for _ in 0..<35 {
                let status = try engine.renderOffline(768, to: buffer)
                XCTAssertEqual(status, .success)
                let output = try XCTUnwrap(buffer.floatChannelData?[0])
                delayed.append((0..<512).map { output[$0 * 3 / 2] * 0.5 })
                let input = delayed.removeFirst()
                if input.contains(where: { abs($0) > 0.001 }) { audibleBlocks += 1 }
                push(input)
                await Task.yield()
            }
            XCTAssertGreaterThan(audibleBlocks, 25)
            try await waitFor { demo.log.filter { $0 == "Listening..." }.count == turn }
            for _ in 0..<26 { push(silence) }
            await drainMainQueue()
            XCTAssertEqual(demo.log.filter { $0 == "[VAD] Speech started" }.count, turn)
            XCTAssertEqual(demo.pipelineState, "listening")
        }
    }

    private func drainMainQueue() async {
        await withCheckedContinuation { continuation in
            DispatchQueue.main.async { continuation.resume() }
        }
    }

    @MainActor
    private func waitFor(_ condition: () -> Bool, line: UInt = #line) async throws {
        let deadline = ContinuousClock.now + .seconds(3)
        while !condition() && ContinuousClock.now < deadline {
            try await Task.sleep(for: .milliseconds(5))
        }
        XCTAssertTrue(condition(), "Timed out waiting for Echo", line: line)
    }
}
#endif
