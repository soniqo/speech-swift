// Based on ISSEN-EOT's Apache-2.0 inference implementation.
import AudioCommon
import Foundation
import Tokenizers

/// Optional text and timing supplied alongside the current user's audio.
public struct IssenEOTContext: Sendable {
    public struct Turn: Sendable {
        public var assistant: String
        public var user: String

        public init(assistant: String, user: String) {
            self.assistant = assistant
            self.user = user
        }
    }

    public var assistantPrompt: String
    public var history: [Turn]
    public var turnDurationSeconds: Double?
    public var silenceSeconds: Double?
    public var partialTranscript: String
    public var metadataTag: String

    public init(
        assistantPrompt: String = "",
        history: [Turn] = [],
        turnDurationSeconds: Double? = nil,
        silenceSeconds: Double? = 0.3,
        partialTranscript: String = "",
        metadataTag: String = ""
    ) {
        self.assistantPrompt = assistantPrompt
        self.history = history
        self.turnDurationSeconds = turnDurationSeconds
        self.silenceSeconds = silenceSeconds
        self.partialTranscript = partialTranscript
        self.metadataTag = metadataTag
    }
}

enum IssenEOTInput {
    static let sampleRate = 16_000
    static let windowSamples = 15 * sampleRate

    static func prepare(
        _ audio: [Float], sampleRate: Int, context: IssenEOTContext
    ) throws -> (waveform: [Float], prompt: String) {
        guard sampleRate > 0 else { throw error("Sample rate must be positive") }
        guard context.turnDurationSeconds?.isFinite != false, context.silenceSeconds?.isFinite != false else {
            throw error("Timing values must be finite")
        }
        let waveform = prepare(audio, sampleRate: sampleRate)
        guard waveform.allSatisfy(\.isFinite) else { throw error("Audio contains a non-finite sample") }
        return (waveform, prompt(context: context, audioDuration: Double(audio.count) / Double(sampleRate)))
    }

    static func tokenize(
        _ prompt: String, using tokenizer: any Tokenizer
    ) throws -> (ids: [Int32], audioIndex: Int) {
        let ids = tokenizer.encode(text: prompt, addSpecialTokens: false)
        let audioPad = Qwen3ASRTokens.audioTokenId
        guard let index = ids.firstIndex(of: audioPad), ids.lastIndex(of: audioPad) == index else {
            throw error("The prompt must contain one audio placeholder")
        }
        guard ids.allSatisfy({ (0..<151_936).contains($0) }) else {
            throw error("The prompt contains a token outside the model vocabulary")
        }
        return (ids.map(Int32.init), index)
    }

    static func probability(_ logit: Float) -> Float {
        1 / (1 + exp(-max(-30, min(30, logit))))
    }

    static func error(_ reason: String) -> AudioModelError {
        .inferenceFailed(operation: "ISSEN-EOT", reason: reason)
    }

    /// The reference resamples with endpoint-aligned linear interpolation.
    static func prepare(_ audio: [Float], sampleRate inputRate: Int) -> [Float] {
        var prepared: [Float]
        if inputRate == sampleRate || audio.isEmpty {
            prepared = Array(audio.suffix(windowSamples))
        } else {
            let count = max(1, Int((Double(audio.count) * Double(sampleRate) / Double(inputRate))
                .rounded(.toNearestOrEven)))
            let scale = Double(audio.count - 1) / Double(max(1, count - 1))
            prepared = (max(0, count - windowSamples)..<count).map { index in
                let position = min(Double(audio.count - 1), Double(index) * scale)
                let lower = Int(position)
                let upper = min(lower + 1, audio.count - 1)
                let fraction = position - Double(lower)
                return Float(Double(audio[lower]) * (1 - fraction) + Double(audio[upper]) * fraction)
            }
        }
        if prepared.count < 1600 {
            prepared.insert(contentsOf: repeatElement(0, count: 1600 - prepared.count), at: 0)
        }
        return prepared
    }

    static func prompt(context: IssenEOTContext, audioDuration: Double) -> String {
        var system = "End-of-turn detector. Reply yes or no."
        if !context.metadataTag.isEmpty {
            system += " [\(context.metadataTag)]"
        }
        var prompt = message("system", system)
        for turn in context.history.suffix(4) {
            prompt += optionalMessage("assistant", turn.assistant, limit: 220)
            prompt += optionalMessage("user", turn.user, limit: 180)
        }
        prompt += optionalMessage("assistant", context.assistantPrompt, limit: 480)

        var metadata: [String] = []
        let transcript = context.partialTranscript.trimmingCharacters(in: .whitespacesAndNewlines)
        if !transcript.isEmpty {
            metadata.append("Transcript: \(String(transcript.unicodeScalars.suffix(360)))")
        }
        let duration = context.turnDurationSeconds ?? (audioDuration * 10).rounded(.toNearestOrEven) / 10
        if duration > 0 {
            metadata.append("Elapsed: \(seconds(duration))s")
        }
        if let silence = context.silenceSeconds, silence >= 0 {
            metadata.append("Silence: \(seconds(silence))s")
        }
        let suffix = metadata.isEmpty ? "" : "\n" + metadata.joined(separator: " | ")
        prompt += message("user", "<|audio_start|><|audio_pad|><|audio_end|>" + suffix)
        return prompt + "<|im_start|>assistant\n"
    }

    private static func message(_ role: String, _ text: String) -> String {
        "<|im_start|>\(role)\n\(text)<|im_end|>\n"
    }

    private static func optionalMessage(_ role: String, _ text: String, limit: Int) -> String {
        let trimmed = text.trimmingCharacters(in: .whitespacesAndNewlines)
        return trimmed.isEmpty ? "" : message(role, String(trimmed.unicodeScalars.suffix(limit)))
    }

    private static func seconds(_ value: Double) -> String {
        String(format: "%.1f", locale: Locale(identifier: "en_US_POSIX"), value)
    }
}

enum IssenEOTProsody {
    /// Ordered terminal energy, silence, voicing, pitch and crossing features.
    static func features(_ audio: [Float]) -> [Float] {
        let frameLength = 320
        let hop = 160
        let tail = Array(audio.suffix(48_000))
        guard tail.count >= frameLength else { return [Float](repeating: 0, count: 16) }

        let frameCount = (tail.count - frameLength) / hop + 1
        var rms: [Float] = []
        var crossingRate: [Float] = []
        for frame in 0..<frameCount {
            let start = frame * hop
            var energy = tail[start] * tail[start]
            var crossings = 0
            for index in (start + 1)..<(start + frameLength) {
                let value = tail[index]
                energy += value * value
                if tail[index - 1] * value < 0 { crossings += 1 }
            }
            rms.append(sqrt(energy / Float(frameLength) + 1e-10))
            crossingRate.append(Float(crossings) / Float(frameLength - 1))
        }

        let logRMS = rms.map { log10($0 + 1e-5) }
        let sorted = rms.sorted()
        let rank = Float(frameCount - 1) * 0.95
        let lower = Int(rank)
        let peak = sorted[lower] + (sorted[min(lower + 1, frameCount - 1)] - sorted[lower])
            * (rank - Float(lower)) + 1e-6
        let threshold = max(0.004, peak * 0.12)
        let active = rms.indices.filter { rms[$0] >= threshold }
        let last = active.last ?? 0
        let silentFrames = active.isEmpty ? frameCount : frameCount - 1 - last
        let silence = min(3, Float(silentFrames) * 0.01)
        let peakLog = log10(peak + 1e-5)
        func energyWindow(_ start: Int, _ end: Int) -> Float {
            let lower = max(0, frameCount - start)
            let upper = max(lower + 1, frameCount - end)
            return mean(logRMS[lower..<upper]) - peakLog
        }
        let earlyEnergy = energyWindow(200, 100)
        let middleEnergy = energyWindow(100, 50)
        let lateEnergy = energyWindow(50, 20)
        let terminalEnergy = energyWindow(20, 0)
        let voicedEnergy = mean(logRMS[max(0, last - 25)...last]) - peakLog
        let endCrossings = mean(crossingRate[max(0, last - 20)...last])
        let midCrossings = last > 20 ? mean(crossingRate[max(0, last - 100)..<(last - 20)]) : endCrossings
        let crossings = max(-2, min(2, (endCrossings + 0.01) / (midCrossings + 0.01) - 1))

        let pitchStart = max(0, last - 80)
        let pitchEnd = last + 1
        let pitchFrames = Array(stride(from: pitchStart, to: pitchEnd, by: max(1, (pitchEnd - pitchStart) / 16)))
        let pitches = pitchFrames.compactMap { frame in
            rms[frame] >= threshold ? pitch(tail, start: frame * hop) : nil
        }
        let pitchMean = pitches.isEmpty ? 0 : mean(pitches)
        let pitchStd = pitches.isEmpty ? 0 : sqrt(mean(pitches.map { ($0 - pitchMean) * ($0 - pitchMean) }))
        var slopeNumerator: Float = 0
        var slopeDenominator: Float = 1e-6
        if pitches.count > 1 {
            for (index, pitch) in pitches.enumerated() {
                let position = 2 * Float(index) / Float(pitches.count - 1) - 1
                slopeNumerator += position * pitch
                slopeDenominator += position * position
            }
        }

        let values = [
            earlyEnergy, middleEnergy, lateEnergy, terminalEnergy,
            lateEnergy - middleEnergy, terminalEnergy - lateEnergy, terminalEnergy - voicedEnergy,
            silence, log1p(silence), Float(active.count) / Float(frameCount),
            Float(pitches.count) / Float(pitchFrames.count), pitchMean, pitchStd,
            slopeNumerator / slopeDenominator, crossings, log1p(Float(audio.count) / 16_000),
        ]
        return values.map { max(-5, min(5, $0)) }
    }

    private static func mean(_ values: some Collection<Float>) -> Float {
        values.reduce(0, +) / Float(values.count)
    }

    private static func pitch(_ samples: [Float], start: Int) -> Float? {
        let end = min(start + 640, samples.count)
        guard end - start >= 512 else { return nil }
        let center = mean(samples[start..<end])
        let downsampled = stride(from: start, to: end, by: 2).map { samples[$0] - center }
        let energy = downsampled.reduce(Float(1e-10)) { $0 + $1 * $1 }
        var bestLag = 22
        var bestCorrelation = -Float.infinity
        for lag in 22..<115 {
            var correlation: Float = 0
            for index in 0..<(downsampled.count - lag) {
                correlation += downsampled[index] * downsampled[index + lag]
            }
            if correlation > bestCorrelation {
                bestCorrelation = correlation
                bestLag = lag
            }
        }
        return bestCorrelation / energy > 0.35 ? log(8000 / Float(bestLag) / 150) : nil
    }
}
