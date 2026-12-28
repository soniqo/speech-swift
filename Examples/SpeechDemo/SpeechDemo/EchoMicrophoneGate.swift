#if os(macOS)
import os
import SpeechCore

/// One gate per Echo session. The main actor changes it while the input tap reads it.
final class EchoMicrophoneGate: Sendable {
    private let muted = OSAllocatedUnfairLock(initialState: false)

    func setMuted(_ value: Bool) {
        muted.withLock { $0 = value }
    }

    /// Bind one session to its tap without capturing the main-actor view model.
    func input(for pipeline: VoicePipeline) -> ([Float]) -> Void {
        { samples in pipeline.pushAudio(self.samplesToPush(samples)) }
    }

    /// Keep the pipeline's audio clock running even while suppressing speaker output.
    func samplesToPush(_ samples: [Float]) -> [Float] {
        let silence = muted.withLock { $0 }
        return silence ? [Float](repeating: 0, count: samples.count) : samples
    }
}
#endif
