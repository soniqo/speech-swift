import Foundation
import XCTest
@testable import Qwen3ASR

final class IssenEOTTests: XCTestCase {
    func testBundleConfigurationRequiresTheKnownArchitecture() throws {
        let config = """
        {
            "model_type": "issen-eot-mlx",
            "format_version": 1,
            "precision": "bf16",
            "sample_rate": 16000,
            "max_audio_seconds": 15,
            "audio_tap_layers": [6, 12, 18],
            "text_tap_layers": [7, 14, 21, 28]
        }
        """
        let decoded = try IssenEOTConfiguration.decode(Data(config.utf8))
        XCTAssertEqual(decoded.audioTapLayers, [6, 12, 18])
        XCTAssertEqual(decoded.textTapLayers, [7, 14, 21, 28])
        XCTAssertThrowsError(try IssenEOTConfiguration.decode(
            Data(config.replacingOccurrences(of: "bf16", with: "int4").utf8)))
    }

    func testInputWindowKeepsNewestAudioAndLeftPadsShortClips() {
        let count = IssenEOTModel.windowSamples
        let long = [Float](repeating: 0.5, count: count) + [1]
        let window = IssenEOTInput.prepare(long, sampleRate: 16_000)
        XCTAssertEqual(window.count, count)
        XCTAssertEqual(window.first, 0.5)
        XCTAssertEqual(window.last, 1)

        let short = IssenEOTInput.prepare([1, 0, -1], sampleRate: 8_000)
        XCTAssertEqual(short.count, 1600)
        let expected: [Float] = [1, 0.6, 0.2, -0.2, -0.6, -1]
        for (sample, reference) in zip(short.suffix(expected.count), expected) {
            XCTAssertEqual(sample, reference, accuracy: 1e-6)
        }
        XCTAssertEqual(short[1593], 0)
    }

    #if canImport(CoreML)
    func testCoreMLBundleAcceptsSupportedWeightFormats() throws {
        let config = """
        {
            "model_type": "issen-eot-coreml",
            "format_version": 1,
            "precision": "fp16",
            "sample_rate": 16000,
            "max_audio_seconds": 15,
            "max_prompt_tokens": 2048
        }
        """
        // Include the INT4 format used by the initial Core ML download.
        for precision in ["fp16", "int8", "int4"] {
            let decoded = try IssenEOTCoreMLConfiguration.decode(
                Data(config.replacingOccurrences(of: "fp16", with: precision).utf8))
            XCTAssertEqual(decoded.maxPromptTokens, 2048)
        }
        XCTAssertThrowsError(try IssenEOTCoreMLConfiguration.decode(
            Data(config.replacingOccurrences(of: "fp16", with: "fp64").utf8)))
    }

    func testCoreMLInputMasksEncoderWindowsAndPadsTheLastChunk() throws {
        let mel = MelFeatures(data: [Float](repeating: 1, count: 128 * 805), melBins: 128, timeFrames: 805)
        let input = IssenEOTCoreMLInput(mel)
        XCTAssertEqual(input.audioTokens, 105)
        XCTAssertEqual(input.chunkWidth, 100)
        XCTAssertEqual(input.chunkCount, 9)

        let features = try input.features()
        let padded = try XCTUnwrap(features["mel_chunks"])
        let mask = try XCTUnwrap(features["attention_bias"])
        XCTAssertEqual(padded.count, 9 * 128 * 100)
        XCTAssertEqual(padded[8 * 128 * 100 + 4].floatValue, 1)
        XCTAssertEqual(padded[8 * 128 * 100 + 5].floatValue, 0)
        XCTAssertEqual(mask[103 * 105 + 103].floatValue, 0)
        XCTAssertEqual(mask[103 * 105 + 104].floatValue, -1e4)
    }

    #endif

    func testPromptMatchesReferenceWithHistoryAndTiming() {
        let context = IssenEOTContext(
            assistantPrompt: " When are you free? ",
            history: [.init(assistant: "Welcome", user: "Hi")],
            silenceSeconds: 0.2, partialTranscript: " next week ", metadataTag: "en")
        let expected = """
        <|im_start|>system
        End-of-turn detector. Reply yes or no. [en]<|im_end|>
        <|im_start|>assistant
        Welcome<|im_end|>
        <|im_start|>user
        Hi<|im_end|>
        <|im_start|>assistant
        When are you free?<|im_end|>
        <|im_start|>user
        <|audio_start|><|audio_pad|><|audio_end|>
        Transcript: next week | Elapsed: 1.6s | Silence: 0.2s<|im_end|>
        <|im_start|>assistant

        """
        XCTAssertEqual(IssenEOTInput.prompt(context: context, audioDuration: 1.6), expected)
    }

    func testProsodyMatchesReferenceForVoicedAudioWithTrailingSilence() {
        let waveform: [Float] = (0..<11_200).map {
            let t = Double($0)
            return Float(0.18 * sin(2 * Double.pi * 187 * t / 16_000) * (0.9 - 0.35 * t / 11_200))
        } + [Float](repeating: 0, count: 4_800)
        // Generated with compute_dsp_prosody at ISSEN revision ec7edd4e.
        let expected: [Float] = [
            0.010280, -0.053083, -1.241478, -3.744062, -1.188395, -2.502584, -3.584958,
            0.29, 0.254642, 0.707071, 1, 0.224512, 0.011471, 0.010940, -0.019822, 0.693147,
        ]
        let features = IssenEOTProsody.features(waveform)
        XCTAssertEqual(features.count, expected.count)
        for (index, pair) in zip(features, expected).enumerated() {
            XCTAssertEqual(pair.0, pair.1, accuracy: 1e-4, "Feature \(index)")
        }
    }
}
