import MLX
import XCTest
@testable import MossTranscribe

final class MossMLXCausalityTests: XCTestCase {
    func testInt8PrefillCannotReadFutureTokens() {
        Device.withDefaultDevice(.cpu) {
            let model = MossMLXTextModel(.init(
                headDimension: 64, hiddenSize: 64, intermediateSize: 128,
                attentionHeads: 1, keyValueHeads: 1, layers: 1,
                rmsNormEpsilon: 1e-6, ropeTheta: 10000, vocabularySize: 16
            ))
            let prefix = MLXArray((1...64).map { sin(Float($0)) }).reshaped([1, 1, 64])
            let suffix = MLXArray((1...64).map { cos(Float($0)) }).reshaped([1, 1, 64])

            func prefill(_ lastToken: MLXArray, afterPrefix: Bool) -> [Float] {
                let cache = model.makeCache(precision: .int8, step: 16)
                if afterPrefix {
                    eval(model.forward(embeddings: prefix, cache: cache))
                }
                let chunk = concatenated([prefix, lastToken], axis: 1)
                let hidden = model.forward(embeddings: chunk, cache: cache)
                return hidden[0, 0].asArray(Float.self)
            }

            for afterPrefix in [false, true] {
                let first = prefill(suffix, afterPrefix: afterPrefix)
                let changed = prefill(-suffix, afterPrefix: afterPrefix)
                XCTAssertEqual(first, changed, "Later tokens must not affect earlier positions")
            }
        }
    }
}
