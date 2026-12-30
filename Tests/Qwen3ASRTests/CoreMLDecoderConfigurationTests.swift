#if canImport(CoreML)
import CoreML
import XCTest
@testable import Qwen3ASR

final class CoreMLDecoderConfigurationTests: XCTestCase {
    func testFixedShapesForGPUOnlyOnAffectedMacOS() {
        let affected = OperatingSystemVersion(majorVersion: 27, minorVersion: 2, patchVersion: 1)
        let normal = MLModelConfiguration().optimizationHints.reshapeFrequency
        for units: MLComputeUnits in [.cpuAndGPU, .all] {
            let pair = CoreMLTextDecoder.makeConfigurations(
                computeUnits: units, embeddingComputeUnits: nil, macOSVersion: affected)
            for config in [pair.embedding, pair.decoder] {
                XCTAssertEqual(config.computeUnits, units)
                XCTAssertEqual(config.optimizationHints.reshapeFrequency, .infrequent)
            }
        }
        let mixed = CoreMLTextDecoder.makeConfigurations(
            computeUnits: .all, embeddingComputeUnits: .cpuOnly, macOSVersion: affected)
        XCTAssertEqual(mixed.embedding.optimizationHints.reshapeFrequency, normal)
        XCTAssertEqual(mixed.decoder.optimizationHints.reshapeFrequency, .infrequent)
        for os in [nil, OperatingSystemVersion(majorVersion: 27, minorVersion: 3, patchVersion: 0)] {
            let pair = CoreMLTextDecoder.makeConfigurations(
                computeUnits: .all, embeddingComputeUnits: nil, macOSVersion: os)
            XCTAssertEqual(pair.embedding.optimizationHints.reshapeFrequency, normal)
            XCTAssertEqual(pair.decoder.optimizationHints.reshapeFrequency, normal)
        }
    }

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
