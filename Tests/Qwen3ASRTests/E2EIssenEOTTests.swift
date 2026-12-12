import AudioCommon
import Foundation
import XCTest
@testable import Qwen3ASR

final class E2EIssenEOTTests: XCTestCase {
    private typealias ReferenceCase = (name: String, audio: [Float], rate: Int, context: IssenEOTContext, logit: Float)

    func testExportMatchesUpstreamOnSpeech() async throws {
        guard let path = ProcessInfo.processInfo.environment["ISSEN_EOT_MODEL_DIR"] else {
            throw XCTSkip("Set ISSEN_EOT_MODEL_DIR to the local ISSEN-EOT MLX export")
        }
        let directory = URL(fileURLWithPath: path, isDirectory: true)
        let model = try await IssenEOTModel.fromDirectory(directory)
        let cases = try testCases()
        try checkReference(cases, backend: "MLX", accuracy: 0.12) { fixture in
            try model.logit(audio: fixture.audio, sampleRate: fixture.rate, context: fixture.context)
        }
        try checkProvider(model, complete: cases[0])
    }

    #if canImport(CoreML)
    func testCoreMLExportMatchesUpstreamOnSpeech() async throws {
        guard let path = ProcessInfo.processInfo.environment["ISSEN_EOT_COREML_DIR"] else {
            throw XCTSkip("Set ISSEN_EOT_COREML_DIR to the local compiled ISSEN-EOT bundle")
        }
        let directory = URL(fileURLWithPath: path, isDirectory: true)
        let model = try await IssenEOTCoreMLModel.fromPretrained(cacheDir: directory, offlineMode: true)
        let cases = try testCases()
        try checkReference(cases, backend: "Core ML", accuracy: 0.18) { fixture in
            try model.logit(audio: fixture.audio, sampleRate: fixture.rate, context: fixture.context)
        }
        try checkProvider(model, complete: cases[0])
        let short = try model.turnCompleteProbability(audio: [Float](repeating: 0, count: 1600), sampleRate: 16_000)
        XCTAssertTrue((0...1).contains(short))
    }

    func testINT8CoreMLExportMatchesUpstreamOnSpeech() async throws {
        guard let path = ProcessInfo.processInfo.environment["ISSEN_EOT_INT8_DIR"] else {
            throw XCTSkip("Set ISSEN_EOT_INT8_DIR to the local compiled ISSEN-EOT INT8 bundle")
        }
        let directory = URL(fileURLWithPath: path, isDirectory: true)
        let model = try await IssenEOTCoreMLModel.fromPretrained(cacheDir: directory, offlineMode: true)
        let cases = try testCases()
        try checkReference(cases, backend: "Core ML INT8", accuracy: 0.18) { fixture in
            try model.logit(audio: fixture.audio, sampleRate: fixture.rate, context: fixture.context)
        }
        try checkProvider(model, complete: cases[0])
        let truncated = cases[1]
        XCTAssertLessThan(try model.predict(
            audio: truncated.audio, sampleRate: truncated.rate, context: truncated.context), 0.3)
    }

    func testCoreMLRepeatedInferenceAcrossAudioLengths() async throws {
        guard let path = ProcessInfo.processInfo.environment["ISSEN_EOT_PROFILE_DIR"] else {
            throw XCTSkip("Set ISSEN_EOT_PROFILE_DIR to compare Core ML formats across audio lengths")
        }
        let directory = URL(fileURLWithPath: path, isDirectory: true)
        let model = try await IssenEOTCoreMLModel.fromDirectory(directory)
        let url = try XCTUnwrap(Bundle.module.url(forResource: "kokoro_continuous_stitched", withExtension: "wav"))
        let (samples, rate) = try AudioFileLoader.loadWAV(url: url)
        let durations: [Double] = [0.1, 0.3, 0.6, 0.9, 1.4, 2.2, 3.1, 4.1, 5.3, 6.7, 8.3, 10.1, 12.4, 15]
        let clips = durations.map { Array(samples.suffix(Int($0 * Double(rate)))) }
        let clock = ContinuousClock()
        let start = clock.now
        for clip in clips {
            let score = try model.turnCompleteProbability(audio: clip, sampleRate: rate)
            XCTAssertTrue((0...1).contains(score))
        }
        let elapsed = (clock.now - start).components
        let seconds = Double(elapsed.seconds) + Double(elapsed.attoseconds) / 1e18
        let audioDuration = Double(clips.reduce(0) { $0 + $1.count }) / Double(rate)
        print("ISSEN-EOT native Core ML profile, \(seconds) s to score \(audioDuration) s, RTF \(seconds / audioDuration)")
    }
    #endif

    private func testCases() throws -> [ReferenceCase] {
        let audioURL = try XCTUnwrap(Bundle.module.url(forResource: "test_audio", withExtension: "wav"))
        let (samples, rate) = try AudioFileLoader.loadWAV(url: audioURL)
        let complete = Array(samples[117_000..<208_800])
        let truncated = Array(samples[117_000..<151_697]) + [Float](repeating: 0, count: 4_800)
        let longURL = try XCTUnwrap(Bundle.module.url(forResource: "kokoro_continuous_stitched", withExtension: "wav"))
        let (long, longRate) = try AudioFileLoader.loadWAV(url: longURL)
        let audioOnly = IssenEOTContext(silenceSeconds: 0.2)
        let withText = IssenEOTContext(
            assistantPrompt: "What did the customer ask you to confirm?",
            history: [.init(assistant: "We are waiting for a replacement part.", user: "I spoke with the supplier.")],
            silenceSeconds: 0.2,
            partialTranscript: "Can you guarantee that the replacement part will be shipped tomorrow?")

        // BF16 reference logits from the released eager PyTorch predictor
        // at ISSEN revision ec7edd4e and Qwen3-ASR revision 7278e1e7.
        return [
            ("completed question", complete, rate, audioOnly, 1.6666176),
            ("truncated question", truncated, rate, audioOnly, -2.208397),
            ("question with text context", complete, rate, withText, 1.6228483),
            ("window cropped to 15 seconds", long, longRate, .init(), -0.14508006),
        ]
    }

    private func checkReference(
        _ cases: [ReferenceCase], backend: String, accuracy: Float, score: (ReferenceCase) throws -> Float
    ) throws {
        let clock = ContinuousClock()
        for fixture in cases {
            let start = clock.now
            let actual = try score(fixture)
            print("ISSEN-EOT \(backend) \(fixture.name): \(actual) in \(clock.now - start)")
            XCTAssertEqual(actual, fixture.logit, accuracy: accuracy, fixture.name)
        }
    }

    private func checkProvider(_ provider: TurnCompletionProvider, complete: ReferenceCase) throws {
        let completedProbability = try provider.turnCompleteProbability(audio: complete.audio, sampleRate: complete.rate)
        XCTAssertGreaterThan(completedProbability, 0.5)
        XCTAssertLessThanOrEqual(completedProbability, 1)
        XCTAssertThrowsError(try provider.turnCompleteProbability(audio: [.nan], sampleRate: complete.rate))
    }
}
