import MLX
import XCTest
@testable import AudioCommon
@testable import Qwen3ASR

final class E2EQwen3ContextPrefixTests: XCTestCase {
    private static let sampleRate = 24_000
    private static let vocabulary = (1...120).map { "Term\($0)Replacement" }.joined(separator: "\n")

    private func loadAudio() throws -> [Float] {
        let url = try XCTUnwrap(Bundle.module.url(forResource: "test_audio", withExtension: "wav"))
        let (samples, sampleRate) = try AudioFileLoader.loadWAV(url: url)
        return AudioFileLoader.resample(samples, from: sampleRate, to: Self.sampleRate)
    }

    private func transcribe(
        _ audio: [Float], model: Qwen3ASRModel, context: String?, prefix: Qwen3ContextPrefix?, noRepeatNgramSize: Int
    ) -> String {
        // The 20-second fixture would otherwise enable trigram blocking in both cases.
        let options = Qwen3DecodingOptions(
            context: context, noRepeatNgramSize: noRepeatNgramSize,
            longInputThresholdSeconds: .infinity, contextPrefix: prefix)
        let duration = Double(audio.count) / Double(Self.sampleRate)
        let effective = options.adaptedFor(audioDurationSeconds: duration)
        XCTAssertEqual(
            Qwen3ASRModel.isGreedyFastPath(effective), noRepeatNgramSize == 0,
            "Unexpected decoder path for noRepeatNgramSize = \(noRepeatNgramSize)")
        return model.transcribe(audio: audio, sampleRate: Self.sampleRate, options: options)
    }

    func testPrefixLeavesTranscriptsUnchanged() async throws {
        let model = try await Qwen3ASRModel.fromPretrained()
        let audio = try loadAudio()
        let prefix = try XCTUnwrap(model.makeContextPrefix(Self.vocabulary))
        XCTAssertGreaterThan(prefix.byteCount, 0)

        let contexts: [String?] = [
            Self.vocabulary,
            Self.vocabulary + "\nThe order was placed last week.",
            "An unrelated context.",
            nil,
        ]
        for context in contexts {
            for noRepeatNgramSize in [0, 3] {
                let expected = transcribe(
                    audio, model: model, context: context, prefix: nil, noRepeatNgramSize: noRepeatNgramSize)
                XCTAssertFalse(expected.isEmpty)
                XCTAssertEqual(
                    transcribe(
                        audio, model: model, context: context, prefix: prefix, noRepeatNgramSize: noRepeatNgramSize),
                    expected)
            }
        }
    }

    func testReusingPrefixKeepsHotwordBiasLocalToEachCall() async throws {
        let model = try await Qwen3ASRModel.fromPretrained()
        let audio = Array(try loadAudio().prefix(10 * Self.sampleRate))
        let prefix = try XCTUnwrap(model.makeContextPrefix(Self.vocabulary))
        let words = HotwordSet(phrases: [
            .init("replacement"), .init("replacement Part", score: 12),
        ])

        func transcribe(prefix: Qwen3ContextPrefix?, hotwords: HotwordSet? = nil) -> String {
            model.transcribe(
                audio: audio, sampleRate: Self.sampleRate,
                options: Qwen3DecodingOptions(
                    context: Self.vocabulary, hotwords: hotwords, contextPrefix: prefix))
        }

        let baseline = transcribe(prefix: nil)
        let biased = transcribe(prefix: nil, hotwords: words)
        XCTAssertNotEqual(biased, baseline)
        XCTAssertTrue(baseline.contains("replacement part"), baseline)
        XCTAssertTrue(biased.contains("replacement Part"), biased)
        XCTAssertEqual(transcribe(prefix: prefix, hotwords: words), biased)
        XCTAssertEqual(transcribe(prefix: prefix), baseline)
    }

    func testDecodingDoesNotChangeThePrefix() async throws {
        let model = try await Qwen3ASRModel.fromPretrained()
        let audio = try loadAudio()
        let prefix = try XCTUnwrap(model.makeContextPrefix(Self.vocabulary))
        let keysBefore = prefix.layerCaches.map { $0.0.asType(.float32).asArray(Float.self) }

        let transcripts = (0..<3).map { _ in
            transcribe(audio, model: model, context: Self.vocabulary, prefix: prefix, noRepeatNgramSize: 3)
        }

        XCTAssertEqual(Set(transcripts).count, 1)
        XCTAssertEqual(prefix.layerCaches.map { $0.0.asType(.float32).asArray(Float.self) }, keysBefore)
    }

    func testExtendingTheContextReusesTheWholeOriginalContext() async throws {
        let model = try await Qwen3ASRModel.fromPretrained()
        let decoder = try XCTUnwrap(model.textDecoder)
        let prefix = try XCTUnwrap(model.makeContextPrefix(Self.vocabulary))
        func textBeforeAudio(context: String?) -> [Int32] {
            Qwen3ASRModel.buildPromptTokenIds(
                language: nil, context: context, tokenizer: model.tokenizer
            ).prefix
        }

        let extended = textBeforeAudio(context: Self.vocabulary + "\nMore text.")
        let reused = try XCTUnwrap(
            prefix.reusableState(
                textBeforeAudio: extended[...], tokenCountWithAudio: extended.count + 100, decoder: decoder))

        let contextTokenCount = prefix.tokenIds.count - textBeforeAudio(context: nil).count
        XCTAssertGreaterThanOrEqual(reused.tokenCount, contextTokenCount)
    }

    func testLogitsMatchOnePassAtTheMinimumLength() async throws {
        let model = try await Qwen3ASRModel.fromPretrained()
        let decoder = try XCTUnwrap(model.textDecoder)
        let tokenIds = Qwen3ASRModel.buildPromptTokenIds(
            language: nil, context: Self.vocabulary, tokenizer: model.tokenizer
        ).prefix
        let embeds = decoder.embedTokens(MLXArray(tokenIds).expandedDimensions(axis: 0))
        func lastLogits(_ hidden: MLXArray) -> MLXArray {
            decoder.embedTokens.asLinear(hidden[0..., (-1)..., 0...]).asType(.float32)
        }

        let onePass = lastLogits(decoder(inputsEmbeds: embeds).0)
        let minimum = Qwen3ContextPrefix.minimumTokensForMatchingKernel
        for firstPartLength in [minimum, tokenIds.count - minimum] {
            let (_, cache) = decoder(inputsEmbeds: embeds[0..., 0..<firstPartLength, 0...])
            let (hidden, _) = decoder(inputsEmbeds: embeds[0..., firstPartLength..., 0...], cache: cache)
            XCTAssertEqual(
                abs(lastLogits(hidden) - onePass).max().item(Float.self), 0, "first part: \(firstPartLength)")
        }
    }

    func testEmptyOrShortContextHasNoPrefix() async throws {
        let model = try await Qwen3ASRModel.fromPretrained()
        XCTAssertNil(model.makeContextPrefix(""))
        XCTAssertNil(model.makeContextPrefix("Term1Replacement"))
        model.unload()
        XCTAssertNil(model.makeContextPrefix(Self.vocabulary))
    }
}
