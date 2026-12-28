import MLX
import XCTest
@testable import AudioCommon
@testable import Qwen3ASR

/// Exercise the public APIs with a real MLX error, without a model download.
/// The small zero-layer decoder still evaluates the token selection path.
final class E2EQwen3ASRMLXErrorTests: XCTestCase {
    private final class FailingDecoder: QuantizedTextModel {
        var failOnCall = 1
        var calls = 0

        override func callAsFunction(
            inputIds: MLXArray? = nil,
            inputsEmbeds: MLXArray? = nil,
            attentionMask: MLXArray? = nil,
            cache: [(MLXArray, MLXArray)]? = nil
        ) -> (MLXArray, [(MLXArray, MLXArray)]) {
            calls += 1
            if calls == failOnCall {
                // Incompatible shapes invoke MLX's error handler. Return a
                // valid tensor so continuing after the error is observable.
                _ = MLXArray([1, 2]) + MLXArray([1, 2, 3])
            }
            return (inputsEmbeds!, [])
        }
    }

    private let audio = [Float](repeating: 0, count: 1600)

    private func makeModel() -> (Qwen3ASRModel, FailingDecoder) {
        var text = TextDecoderConfig.small
        text.hiddenSize = 64
        text.numLayers = 0
        let config = Qwen3AudioEncoderConfig(
            dModel: 64, encoderAttentionHeads: 1, encoderFFNDim: 64, encoderLayers: 0,
            numMelBins: 128, maxSourcePositions: 1500, outputDim: text.hiddenSize,
            downsampleHiddenSize: 4, convChunksize: 500, nWindow: 50, nWindowInfer: 800,
            dropout: 0, attentionDropout: 0, activationDropout: 0, layerNormEps: 1e-5,
            convOutInputDim: 64)
        let model = Qwen3ASRModel(audioConfig: config, textConfig: text)
        let decoder = FailingDecoder(config: text)
        model.textDecoder = decoder
        model.setTokenizer(Qwen3Tokenizer(idToToken: [0: "partial"]))
        return (model, decoder)
    }

    func testNonthrowingOverloadsDiscardPartialTextAndRecover() throws {
        let (model, decoder) = makeModel()
        let options = Qwen3DecodingOptions(maxTokens: 3, noRepeatNgramSize: 3)
        // The outer handler makes a missing inner guard a test failure
        // without letting MLX's default handler terminate the test process.
        try withError {
            XCTAssertEqual(model.transcribe(audio: audio, maxTokens: 3), "")
            XCTAssertEqual(decoder.calls, 1)
            decoder.calls = 0
            decoder.failOnCall = 2
            XCTAssertEqual(model.transcribe(audio: audio, options: options), "")
            XCTAssertEqual(decoder.calls, 2)
            decoder.failOnCall = 0
            XCTAssertFalse(model.transcribe(audio: audio, maxTokens: 1).isEmpty)
        }
    }

    func testThrowingOverloadsPropagateMLXErrorAndStopDecoding() throws {
        let (model, decoder) = makeModel()
        try withError {
            XCTAssertThrowsError(try model.transcribeThrowing(audio: audio)) {
                XCTAssertTrue($0 is MLXError)
            }
            XCTAssertEqual(decoder.calls, 1)
            decoder.calls = 0
            decoder.failOnCall = 2
            let options = Qwen3DecodingOptions(maxTokens: 4, noRepeatNgramSize: 3)
            XCTAssertThrowsError(try model.transcribeCheckingCancellation(
                audio: audio, options: options)
            ) { XCTAssertTrue($0 is MLXError) }
            XCTAssertEqual(decoder.calls, 2)
        }
    }
}
