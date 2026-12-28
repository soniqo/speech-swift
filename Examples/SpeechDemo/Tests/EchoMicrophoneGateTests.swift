#if os(macOS)
import XCTest
@testable import SpeechDemo

final class EchoMicrophoneGateTests: XCTestCase {
    func testMutedInputPreservesTimingWithSilence() {
        let gate = EchoMicrophoneGate()
        let samples: [Float] = [0.2, -0.4, 0.6]
        gate.setMuted(true)
        XCTAssertEqual(gate.samplesToPush(samples), [0, 0, 0])
        XCTAssertEqual(gate.samplesToPush([]), [])
    }

    func testUnmutedInputPassesThroughAfterPlayback() {
        let gate = EchoMicrophoneGate()
        let samples: [Float] = [0.2, -0.4, 0.6]
        XCTAssertEqual(gate.samplesToPush(samples), samples)
        gate.setMuted(true)
        gate.setMuted(false)
        XCTAssertEqual(gate.samplesToPush(samples), samples)
    }
}
#endif
