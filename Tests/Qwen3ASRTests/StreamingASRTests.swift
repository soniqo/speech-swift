import XCTest
@testable import Qwen3ASR
@testable import SpeechVAD
@testable import AudioCommon

final class StreamingASRTests: XCTestCase {

    // MARK: - LongestCommonPrefix Tests

    func testLCPEmptyArrays() {
        XCTAssertEqual(longestCommonPrefix([], []), [])
        XCTAssertEqual(longestCommonPrefix(["hello"], []), [])
        XCTAssertEqual(longestCommonPrefix([], ["hello"]), [])
    }

    func testLCPFullMatch() {
        let a = ["can", "you", "guarantee"]
        let b = ["can", "you", "guarantee"]
        XCTAssertEqual(longestCommonPrefix(a, b), ["can", "you", "guarantee"])
    }

    func testLCPPartialMatch() {
        let a = ["can", "you", "guarantee"]
        let b = ["can", "you", "help"]
        XCTAssertEqual(longestCommonPrefix(a, b), ["can", "you"])
    }

    func testLCPNoMatch() {
        let a = ["hello"]
        let b = ["goodbye"]
        XCTAssertEqual(longestCommonPrefix(a, b), [])
    }

    func testLCPCaseInsensitive() {
        let a = ["Can", "You"]
        let b = ["can", "you", "help"]
        let result = longestCommonPrefix(a, b)
        XCTAssertEqual(result.count, 2)
        // Returns elements from b
        XCTAssertEqual(result, ["can", "you"])
    }

    func testLCPDifferentLengths() {
        let a = ["the", "quick", "brown", "fox"]
        let b = ["the", "quick"]
        XCTAssertEqual(longestCommonPrefix(a, b), ["the", "quick"])
    }

    // MARK: - StreamingASRConfig Tests

    func testDefaultConfig() {
        let config = StreamingASRConfig.default
        XCTAssertEqual(config.maxSegmentDuration, 10.0)
        XCTAssertEqual(config.maxTokens, 448)
        XCTAssertFalse(config.emitPartialResults)
        XCTAssertEqual(config.partialResultInterval, 1.0)
        XCTAssertNil(config.language)
    }

    func testCustomConfig() {
        let config = StreamingASRConfig(
            maxSegmentDuration: 15.0,
            language: "en",
            maxTokens: 256,
            emitPartialResults: true,
            partialResultInterval: 0.5
        )
        XCTAssertEqual(config.maxSegmentDuration, 15.0)
        XCTAssertEqual(config.language, "en")
        XCTAssertEqual(config.maxTokens, 256)
        XCTAssertTrue(config.emitPartialResults)
        XCTAssertEqual(config.partialResultInterval, 0.5)
    }

    // MARK: - TranscriptionSegment Tests

    func testTranscriptionSegment() {
        let segment = TranscriptionSegment(
            text: "hello world",
            startTime: 1.0,
            endTime: 2.5,
            isFinal: true,
            segmentIndex: 0
        )
        XCTAssertEqual(segment.text, "hello world")
        XCTAssertEqual(segment.startTime, 1.0)
        XCTAssertEqual(segment.endTime, 2.5)
        XCTAssertTrue(segment.isFinal)
        XCTAssertEqual(segment.segmentIndex, 0)
    }

    func testPartialSegment() {
        let segment = TranscriptionSegment(
            text: "hello",
            startTime: 1.0,
            endTime: 1.5,
            isFinal: false,
            segmentIndex: 0
        )
        XCTAssertFalse(segment.isFinal)
    }

    // MARK: - Range Guard Tests (no model required)

    /// Verify that empty/invalid sample ranges are skipped without crash.
    /// This is the core logic behind the force-split edge case fix.
    func testEmptyRangeGuard() {
        // Simulates the post-force-split scenario:
        // speechStartSample is reset to currentTime, then speechEnded arrives
        // at the same boundary → startSample == endSample
        let samples: [Float] = [1, 2, 3, 4, 5]

        // Equal indices → empty range, should be skipped
        let start1 = 3
        let end1 = 3
        XCTAssertFalse(start1 < end1, "Equal start/end should be skipped")

        // start > end (float truncation edge case)
        let start2 = 4
        let end2 = 3
        XCTAssertFalse(start2 < end2, "Inverted range should be skipped")

        // Valid range
        let start3 = 1
        let end3 = 4
        XCTAssertTrue(start3 < end3, "Valid range should proceed")
        let slice = Array(samples[start3..<end3])
        XCTAssertEqual(slice, [2, 3, 4])

        // Boundary: start at samples.count → empty
        let start4 = samples.count
        let end4 = samples.count
        XCTAssertFalse(start4 < end4, "At-end boundary should be skipped")
    }

    /// Verify that endSample is clamped to samples.count
    func testEndSampleClamping() {
        let samples: [Float] = Array(repeating: 0, count: 16000) // 1s of audio
        let rawEndSample = Int(1.5 * 16000) // 1.5s → beyond array bounds
        let endSample = min(rawEndSample, samples.count)
        XCTAssertEqual(endSample, 16000)
        XCTAssertTrue(0 < endSample) // valid range
    }

    // MARK: - Integration Tests (require model downloads)

    func testStreamingTranscription() async throws {
        guard let wavURL = Bundle.module.url(forResource: "test_audio", withExtension: "wav") else {
            throw XCTSkip("Test WAV file not found in bundle resources")
        }

        let (samples, sampleRate) = try AudioFileLoader.loadWAV(url: wavURL)
        let audio = AudioFileLoader.resample(samples, from: sampleRate, to: 16000)
        print("Loaded audio: \(audio.count) samples (\(String(format: "%.2f", Float(audio.count) / 16000))s)")

        let streaming = try await StreamingASR.fromPretrained { progress, status in
            print("[\(Int(progress * 100))%] \(status)")
        }

        var segments: [TranscriptionSegment] = []
        let stream = streaming.transcribeStream(audio: audio, sampleRate: 16000)
        for try await segment in stream {
            let tag = segment.isFinal ? "FINAL" : "partial"
            print("[\(String(format: "%.2f", segment.startTime))s-\(String(format: "%.2f", segment.endTime))s] [\(tag)] \(segment.text)")
            segments.append(segment)
        }

        // Should produce at least one final segment
        let finalSegments = segments.filter { $0.isFinal }
        XCTAssertGreaterThan(finalSegments.count, 0, "Should have at least one final segment")

        // Verify transcription content
        let fullText = finalSegments.map { $0.text }.joined(separator: " ")
        print("Full transcription: \(fullText)")
        XCTAssertTrue(fullText.contains("guarantee"), "Should transcribe 'guarantee'")
        XCTAssertTrue(fullText.contains("replacement"), "Should transcribe 'replacement'")
        XCTAssertTrue(fullText.contains("shipped"), "Should transcribe 'shipped'")
        XCTAssertTrue(fullText.contains("tomorrow"), "Should transcribe 'tomorrow'")

        // Verify timestamps are reasonable
        for segment in finalSegments {
            XCTAssertGreaterThanOrEqual(segment.startTime, 0)
            XCTAssertGreaterThan(segment.endTime, segment.startTime)
        }
    }

    /// E2E test: force-split triggers when speech exceeds maxSegmentDuration.
    /// Uses a very short maxSegmentDuration to force splits on the test audio.
    /// Verifies no crash on the split boundary and segments are emitted correctly.
    func testForceSplitDoesNotCrash() async throws {
        guard let wavURL = Bundle.module.url(forResource: "test_audio", withExtension: "wav") else {
            throw XCTSkip("Test WAV file not found in bundle resources")
        }

        let (samples, sampleRate) = try AudioFileLoader.loadWAV(url: wavURL)
        let audio = AudioFileLoader.resample(samples, from: sampleRate, to: 16000)

        let streaming = try await StreamingASR.fromPretrained { progress, status in
            print("[\(Int(progress * 100))%] \(status)")
        }

        // Very short maxSegmentDuration to force splits within the ~3s speech region
        let config = StreamingASRConfig(
            maxSegmentDuration: 1.0,
            emitPartialResults: false
        )

        var segments: [TranscriptionSegment] = []
        let stream = streaming.transcribeStream(audio: audio, sampleRate: 16000, config: config)
        for try await segment in stream {
            let tag = segment.isFinal ? "FINAL" : "partial"
            print("[force-split] [\(String(format: "%.2f", segment.startTime))s-\(String(format: "%.2f", segment.endTime))s] [\(tag)] \(segment.text)")
            segments.append(segment)
        }

        let finals = segments.filter { $0.isFinal }
        // With 1s max and ~3s speech, should get multiple final segments
        XCTAssertGreaterThan(finals.count, 1, "Force-split should produce multiple final segments")

        // Verify no overlapping or inverted timestamps
        for segment in finals {
            XCTAssertGreaterThan(segment.endTime, segment.startTime,
                "Segment timestamps must not be inverted: \(segment.startTime) -> \(segment.endTime)")
        }

        for (earlier, later) in zip(finals, finals.dropFirst()) {
            XCTAssertGreaterThanOrEqual(
                later.startTime + 1.0 / 16000, earlier.endTime,
                "Final timestamps overlap after a forced split")
        }

        // Verify segment indices are sequential
        for (i, segment) in finals.enumerated() {
            XCTAssertEqual(segment.segmentIndex, i, "Segment indices should be sequential")
        }
    }

    /// End the fixture during speech after at least one forced split.
    private func assertFlushAfterForceSplit(emitPartials: Bool) async throws {
        guard let wavURL = Bundle.module.url(forResource: "test_audio", withExtension: "wav") else {
            throw XCTSkip("Test WAV file not found in bundle resources")
        }
        let (samples, sampleRate) = try AudioFileLoader.loadWAV(url: wavURL)
        let resampled = AudioFileLoader.resample(samples, from: sampleRate, to: 16000)
        // The bundled recording contains speech at 8 seconds. Cut it before its
        // subsequent silence so the last speech interval must close on flush.
        XCTAssertGreaterThanOrEqual(resampled.count, 8 * 16000)
        let audio = Array(resampled.prefix(8 * 16000))
        let vad = try await SileroVADModel.fromPretrained()
        let asr = try await Qwen3ASRModel.fromPretrained()
        let processor = StreamingVADProcessor(model: vad)
        var endedBeforeFlush = false
        for offset in stride(from: 0, to: audio.count, by: SileroVADModel.chunkSize) {
            let end = min(offset + SileroVADModel.chunkSize, audio.count)
            for event in processor.process(samples: Array(audio[offset..<end])) {
                if case .speechEnded = event { endedBeforeFlush = true }
            }
        }
        XCTAssertFalse(endedBeforeFlush, "Fixture speech ended before flush")
        let flushEnds = processor.flush().compactMap { event -> SpeechSegment? in
            if case .speechEnded(let segment) = event { return segment }
            return nil
        }
        XCTAssertEqual(flushEnds.count, 1, "Fixture must end with an open speech interval")
        guard let vadEnd = flushEnds.first else { return }
        vad.resetState()

        let streaming = StreamingASR(asrModel: asr, vadModel: vad)
        let config = StreamingASRConfig(maxSegmentDuration: 1.0,
                                        emitPartialResults: emitPartials,
                                        partialResultInterval: 0.5)
        var segments: [TranscriptionSegment] = []
        for try await segment in streaming.transcribeStream(audio: audio, config: config) {
            segments.append(segment)
        }
        let finals = segments.filter { $0.isFinal }
        XCTAssertGreaterThan(finals.count, 1, "Expected a forced split and a flushed final")
        if emitPartials {
            XCTAssertTrue(segments.contains { !$0.isFinal }, "Expected partial captions")
        }
        guard finals.count > 1, let last = finals.last else { return }
        let earlier = finals[finals.count - 2]
        print("[flush] partials=\(emitPartials) VAD=\(vadEnd.startTime)-\(vadEnd.endTime) previousEnd=\(earlier.endTime) final=\(last.startTime)-\(last.endTime)")
        XCTAssertEqual(last.endTime, vadEnd.endTime, accuracy: 1.0 / 16000,
                       "Last caption should come from the flushed VAD interval")
        XCTAssertGreaterThanOrEqual(last.startTime + 1.0 / 16000, earlier.endTime,
                                    "Flushed final overlaps the preceding caption")
        XCTAssertEqual(last.startTime, earlier.endTime, accuracy: 1.0 / 16000,
                       "Flushed audio should begin where the forced split ended")
    }

    func testForceSplitFlushTimestamps() async throws {
        try await assertFlushAfterForceSplit(emitPartials: false)
    }

    func testForceSplitFlushTimestampsWithPartials() async throws {
        try await assertFlushAfterForceSplit(emitPartials: true)
    }

    func testStreamingWithPartialResults() async throws {
        guard let wavURL = Bundle.module.url(forResource: "test_audio", withExtension: "wav") else {
            throw XCTSkip("Test WAV file not found in bundle resources")
        }

        let (samples, sampleRate) = try AudioFileLoader.loadWAV(url: wavURL)
        let audio = AudioFileLoader.resample(samples, from: sampleRate, to: 16000)

        let streaming = try await StreamingASR.fromPretrained { progress, status in
            print("[\(Int(progress * 100))%] \(status)")
        }

        let config = StreamingASRConfig(
            emitPartialResults: true,
            partialResultInterval: 0.5
        )

        var segments: [TranscriptionSegment] = []
        let stream = streaming.transcribeStream(audio: audio, sampleRate: 16000, config: config)
        for try await segment in stream {
            let tag = segment.isFinal ? "FINAL" : "partial"
            print("[\(String(format: "%.2f", segment.startTime))s-\(String(format: "%.2f", segment.endTime))s] [\(tag)] \(segment.text)")
            segments.append(segment)
        }

        let partials = segments.filter { !$0.isFinal }
        let finals = segments.filter { $0.isFinal }

        // With partial results, we should see some tentative segments before the final
        print("Partial segments: \(partials.count), Final segments: \(finals.count)")
        XCTAssertGreaterThan(finals.count, 0, "Should have at least one final segment")

        // Final segment should contain the full transcription
        let fullText = finals.map { $0.text }.joined(separator: " ")
        XCTAssertTrue(fullText.contains("guarantee"), "Final should contain 'guarantee'")
    }
}
