#if canImport(CoreML)
import CoreML
import XCTest
@testable import SupertonicTTS

final class SupertonicGraphTests: XCTestCase {
    func testSpecializationKeepsGPUEnabledOnMacOS272() {
        for patch in [0, 1, 2] {
            let version = OperatingSystemVersion(majorVersion: 27, minorVersion: 2, patchVersion: patch)
            for units in [MLComputeUnits.all, .cpuAndGPU, .cpuOnly, .cpuAndNeuralEngine] {
                let config = SupertonicBridge.latentConfiguration(computeUnits: units, macOSVersion: version)
                XCTAssertEqual(config.computeUnits, units)
                let usesGPU = units == .all || units == .cpuAndGPU
                XCTAssertEqual(config.optimizationHints.reshapeFrequency, usesGPU ? .infrequent : .frequent)
            }
        }
    }

    func testSpecializedModelsAreReleasedBeforeReload() throws {
        final class Pair {}
        weak var previous: Pair?
        var loads = 0
        let cache = try SupertonicLatentCache(specialize: true) {
            XCTAssertNil(previous, "Overlapping models retain the old Metal plans")
            let pair = Pair()
            previous = pair
            loads += 1
            return pair
        }
        for length in [17, 18, 19, 20, 17, 20] {
            try cache.withModels(for: length) { XCTAssertTrue($0 === previous) }
        }
        XCTAssertEqual(loads, 1)
        try cache.withModels(for: 21) { XCTAssertTrue($0 === previous) }
        XCTAssertEqual(loads, 2)
    }

    func testUnspecializedModelsStayLoadedAcrossLengths() throws {
        var loads = 0
        let cache = try SupertonicLatentCache(specialize: false) {
            loads += 1
            return loads
        }
        for length in 17...32 {
            try cache.withModels(for: length) { XCTAssertEqual($0, 1) }
        }
        XCTAssertEqual(loads, 1)
    }

    func testFailedReloadCanBeRetried() throws {
        enum Failure: Error { case load }
        var loads = 0
        let cache = try SupertonicLatentCache(specialize: true) {
            loads += 1
            if loads == 2 { throw Failure.load }
            return loads
        }
        for length in 17...20 {
            try cache.withModels(for: length) { XCTAssertEqual($0, 1) }
        }
        XCTAssertThrowsError(try cache.withModels(for: 21) { $0 })
        let retried = try cache.withModels(for: 21) { $0 }
        XCTAssertEqual(retried, 3)
    }

    func testOtherPlatformsKeepDefaultReshapePolicy() {
        let versions: [OperatingSystemVersion?] = [
            nil,
            .init(majorVersion: 26, minorVersion: 2, patchVersion: 0),
            .init(majorVersion: 27, minorVersion: 1, patchVersion: 0),
            .init(majorVersion: 27, minorVersion: 3, patchVersion: 0),
            .init(majorVersion: 28, minorVersion: 2, patchVersion: 0)
        ]
        for version in versions {
            let config = SupertonicBridge.latentConfiguration(computeUnits: .cpuAndGPU, macOSVersion: version)
            XCTAssertEqual(config.computeUnits, .cpuAndGPU)
            XCTAssertEqual(config.optimizationHints.reshapeFrequency, .frequent)
        }
    }
}
#endif
