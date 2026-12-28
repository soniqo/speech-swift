#if canImport(CoreML)
import CoreML
import XCTest
@testable import Qwen3ASR

final class CoreMLDecoderConfigurationTests: XCTestCase {
    func testEmbeddingInheritsNondefaultDecoderComputeUnits() {
        let configurations = CoreMLTextDecoder.makeConfigurations(
            computeUnits: .cpuAndGPU,
            embeddingComputeUnits: nil
        )
        XCTAssertEqual(configurations.decoder.computeUnits, .cpuAndGPU)
        XCTAssertEqual(configurations.embedding.computeUnits, .cpuAndGPU)
    }

    func testEmbeddingOverridePreservesDecoderComputeUnits() {
        let configurations = CoreMLTextDecoder.makeConfigurations(
            computeUnits: .cpuAndNeuralEngine,
            embeddingComputeUnits: .cpuOnly
        )
        XCTAssertEqual(configurations.decoder.computeUnits, .cpuAndNeuralEngine)
        XCTAssertEqual(configurations.embedding.computeUnits, .cpuOnly)
    }
}
#endif
