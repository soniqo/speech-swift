#if canImport(AVFoundation)
import AudioCommon
import AVFoundation
import XCTest

/// Exercise completion without opening the system audio device.
final class PlaybackCompletionTests: XCTestCase {
    func testStopAllowsOneCompletionForTheNextReply() {
        let player = StreamingAudioPlayer()
        var finishes = 0
        player.onPlaybackFinished = { finishes += 1 }
        player.markGenerationComplete()
        player.stop()
        player.markGenerationComplete()
        player.markGenerationComplete()
        XCTAssertEqual(finishes, 2)
    }

    func testFadeOutAllowsOneCompletionForTheNextReply() {
        let player = StreamingAudioPlayer()
        var finishes = 0
        player.onPlaybackFinished = { finishes += 1 }
        player.markGenerationComplete()
        player.fadeOutAndStop()
        player.markGenerationComplete()
        player.markGenerationComplete()
        XCTAssertEqual(finishes, 2)
    }

    @MainActor
    func testQueuedCompletionCannotFinishANewReply() async throws {
        let engine = AVAudioEngine()
        let format = try XCTUnwrap(AVAudioFormat(standardFormatWithSampleRate: 24_000, channels: 1))
        try engine.enableManualRenderingMode(.offline, format: format, maximumFrameCount: 512)
        let player = StreamingAudioPlayer()
        player.attach(to: engine, format: format)
        try engine.start()
        defer {
            player.detach(from: engine)
            engine.stop()
        }

        let buffer = try XCTUnwrap(AVAudioPCMBuffer(pcmFormat: format, frameCapacity: 512))
        var finishes = 0
        player.onPlaybackFinished = { finishes += 1 }
        try player.play(samples: [Float](repeating: 0.1, count: 512), sampleRate: 24_000)
        player.markGenerationComplete()
        // The second render queues the completion on the main thread.
        for _ in 0..<2 {
            let status = try engine.renderOffline(512, to: buffer)
            XCTAssertEqual(status, .success)
        }
        player.resetGeneration()
        XCTAssertFalse(player.isPlaying)
        await withCheckedContinuation { continuation in
            DispatchQueue.main.async { continuation.resume() }
        }
        XCTAssertEqual(finishes, 0)
        player.markGenerationComplete()
        XCTAssertEqual(finishes, 1)
    }
}
#endif
