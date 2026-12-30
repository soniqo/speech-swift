import CoreML
import XCTest
@testable import AudioCommon

final class StatefulCoreMLLoaderTests: XCTestCase {
    private let affected = OperatingSystemVersion(majorVersion: 27, minorVersion: 2, patchVersion: 1)

    private func failure(_ message: String, domain: String = MLModelErrorDomain) -> NSError {
        NSError(domain: domain, code: 0, userInfo: [NSLocalizedDescriptionKey: message])
    }

    func testKeepsWorkingDefaultAndDoesNotRetryGPUFailure() throws {
        let picked = try CoreMLLoader.loadStateful(
            preferred: .cpuOnly, allowGPUFallback: true, macOSVersion: affected, environment: [:]
        ) { $0 }
        XCTAssertEqual(picked, .cpuOnly)

        var attempts = [MLComputeUnits]()
        XCTAssertThrowsError(try CoreMLLoader.loadStateful(
            preferred: .cpuOnly, allowGPUFallback: true, macOSVersion: affected, environment: [:]
        ) { units -> Void in
            attempts.append(units)
            throw failure("error code: -14.")
        })
        XCTAssertEqual(attempts, [.cpuOnly, .cpuAndGPU])
    }

    func testRetryOnlyAfterKnownLoadFailure() throws {
        for route: MLComputeUnits in [.cpuOnly, .cpuAndNeuralEngine, .all] {
            var attempts = [MLComputeUnits]()
            let result = try CoreMLLoader.loadStateful(
                preferred: route, allowGPUFallback: true, macOSVersion: affected, environment: [:]
            ) { units in
                attempts.append(units)
                if attempts.count == 1 {
                    throw failure(route == .all
                        ? "The .functionName property must be nil unless the model type is ML Program."
                        : "error code: -14.")
                }
                return units
            }
            XCTAssertEqual(result, .cpuAndGPU)
            XCTAssertEqual(attempts, [route, .cpuAndGPU])
        }
    }

    func testNoRetryForExplicitRoutesOtherPlatformsOrUnrelatedFailures() {
        let error = failure("error code: -14.")
        let next = OperatingSystemVersion(majorVersion: 27, minorVersion: 3, patchVersion: 0)
        func check(_ os: OperatingSystemVersion?, _ expected: NSError,
                   allow: Bool = true, environment: [String: String] = [:]) {
            var attempts = [MLComputeUnits]()
            XCTAssertThrowsError(try CoreMLLoader.loadStateful(
                preferred: .cpuOnly, allowGPUFallback: allow, macOSVersion: os, environment: environment
            ) { units -> Void in
                attempts.append(units)
                throw expected
            }) { XCTAssertEqual($0 as NSError, expected) }
            XCTAssertEqual(attempts, [.cpuOnly])
        }
        check(affected, error, allow: false)
        for override in ["cpuOnly", "ane", "gpu", "all"] {
            check(affected, error, environment: [CoreMLComputeUnitsResolver.envKey: override])
        }
        check(nil, error)
        check(next, error)
        check(affected, failure("missing file"))
        check(affected, failure("Cannot read model-14.mlmodelc"))
        check(affected, failure("error code: -140."))
        check(affected, failure("error code: -14.", domain: NSCocoaErrorDomain))
    }
}
