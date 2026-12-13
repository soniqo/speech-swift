// Adapted from mlx-audio-swift at ea001a1087a813abd1d73d7267fb9f807bddb319.
// See ThirdPartyNotices/NemotronTranscribe.txt.

import Foundation
import MLX
import MLXLMCommon
import MLXNN

enum NemotronModelOptWeights {
    static func tensors(in directory: URL, shards: [String], expertCount: Int) throws
        -> [String: MLXArray]
    {
        var source: [String: MLXArray] = [:]
        for file in shards {
            let shard = try MLX.loadArrays(url: directory.appendingPathComponent(file))
            for (name, tensor) in shard {
                guard source.updateValue(tensor, forKey: name) == nil else {
                    throw NemotronTranscribeError.invalidCheckpoint("Duplicate tensor \(name)")
                }
            }
        }
        try prepare(&source)
        var weights = remap(source)
        source.removeAll()
        try packExperts(&weights, count: expertCount)
        return weights
    }

    static func decodeFP8(_ weight: MLXArray, scale: MLXArray) throws -> MLXArray {
        guard weight.dtype == .uint8, [2, 3].contains(weight.ndim), scale.dtype.isFloatingPoint else {
            throw NemotronTranscribeError.invalidCheckpoint("Invalid FP8 weight or scale type")
        }
        let dtype = scale.dtype == .float32 ? DType.bfloat16 : scale.dtype
        var multiplier = scale.asType(.float32)
        if scale.size == 1 {
            multiplier = multiplier.reshaped([])
        } else if scale.shape == Array(weight.shape.dropLast()) {
            multiplier = multiplier.expandedDimensions(axis: -1)
        } else if weight.ndim == 3 && scale.shape == Array(weight.shape.dropLast(2)) {
            multiplier = multiplier.reshaped(-1, 1, 1)
        } else if scale.shape != Array(weight.shape.dropLast()) + [1] {
            throw NemotronTranscribeError.invalidCheckpoint("Invalid FP8 scale shape")
        }
        return (MLXArray(fp8Values)[weight.asType(.uint32)] * multiplier).asType(dtype)
    }

    private static let fp8Values: [Float] = (0..<256).map { byte in
        let exponent = (byte >> 3) & 15
        let mantissa = byte & 7
        let value: Float
        switch (exponent, mantissa) {
        case (0, _): value = Float(mantissa) / 512
        case (15, 7): value = .nan
        default: value = (1 + Float(mantissa) / 8) * pow(2, Float(exponent - 7))
        }
        return byte & 128 == 0 ? value : -value
    }

    private static func prepare(_ weights: inout [String: MLXArray]) throws {
        let scales = weights.keys.filter { $0.hasSuffix(".weight_scale") }.sorted()
        guard !scales.isEmpty else {
            throw NemotronTranscribeError.invalidCheckpoint("Missing ModelOpt weight scales")
        }
        var decoded: [MLXArray] = []
        var decodedBytes = 0
        for key in scales {
            let path = String(key.dropLast(".weight_scale".count))
            guard let weight = weights.removeValue(forKey: path + ".weight"),
                  let scale = weights.removeValue(forKey: key) else {
                throw NemotronTranscribeError.invalidCheckpoint("Missing quantized tensor \(path)")
            }
            if let global = weights[path + ".weight_scale_2"] {
                guard weight.dtype == .uint8, scale.dtype == .uint8,
                      weight.ndim == 2, scale.ndim == 2, weight.dim(0) == scale.dim(0),
                      weight.dim(1) == scale.dim(1) * 8, weight.dim(1) % 4 == 0,
                      global.dtype.isFloatingPoint, global.size == 1 else {
                    throw NemotronTranscribeError.invalidCheckpoint("Invalid NVFP4 tensor \(path)")
                }
                weights[path + ".weight"] = weight.view(dtype: .uint32)
                weights[path + ".scales"] = scale
                weights[path + ".weight_scale_2"] = global.asType(.float32).reshaped([])
            } else {
                let value = try decodeFP8(weight, scale: scale)
                weights[path + ".weight"] = value
                decoded.append(value)
                decodedBytes += value.size * value.dtype.size
                if decodedBytes >= 64 * 1024 * 1024 {
                    eval(decoded)
                    decoded.removeAll(keepingCapacity: true)
                    decodedBytes = 0
                    Memory.clearCache()
                }
            }
        }
        eval(decoded)
        Memory.clearCache()
        for key in Array(weights.keys) where key.hasSuffix(".input_scale") {
            weights.removeValue(forKey: key)
        }
    }

    private static func remap(_ source: [String: MLXArray]) -> [String: MLXArray] {
        var weights: [String: MLXArray] = [:]
        for (key, tensor) in source {
            let path = key.hasPrefix("backbone.") || key.hasPrefix("lm_head.") ? "llm." + key : key
            let name = path
                .replacingOccurrences(of: ".ffn.net.0.", with: ".ffn.linear1.")
                .replacingOccurrences(of: ".ffn.net.3.", with: ".ffn.linear2.")
                .replacingOccurrences(of: ".preprocessor.featurizer.", with: ".preprocessor.")
            if name.hasSuffix(".conv1d.weight"), tensor.ndim == 3, tensor.dim(1) == 1 {
                weights[name] = tensor.transposed(0, 2, 1)
            } else if name.hasSuffix(".subpixel_upsample.weight"), tensor.ndim == 3, tensor.dim(-1) == 3 {
                weights[name] = tensor.transposed(0, 2, 1)
            } else if name.hasPrefix("llm."), name.hasSuffix(".gate.weight") {
                weights[name] = tensor.asType(.float32)
            } else {
                weights[name] = tensor
            }
        }
        return weights
    }

    private static func packExperts(_ weights: inout [String: MLXArray], count: Int) throws {
        for (projection, target) in [("up_proj", "fc1"), ("down_proj", "fc2")] {
            let suffix = ".experts.0.\(projection).weight"
            for key in weights.keys.filter({ $0.hasSuffix(suffix) }).sorted() {
                let prefix = String(key.dropLast(suffix.count))
                for (field, destination) in [
                    ("weight", "\(target).weight"), ("scales", "\(target).scales"),
                    ("weight_scale_2", "\(target)_scale"),
                ] {
                    let values = try (0..<count).map { expert -> MLXArray in
                        let source = "\(prefix).experts.\(expert).\(projection).\(field)"
                        guard let value = weights.removeValue(forKey: source) else {
                            throw NemotronTranscribeError.invalidCheckpoint("Missing expert tensor \(source)")
                        }
                        return value
                    }
                    let packed = stacked(values)
                    eval(packed)
                    weights["\(prefix).switch_mlp.\(destination)"] = packed
                }
                Memory.clearCache()
            }
        }
    }

    static func installQuantization(in model: Module, weights: [String: MLXArray]) throws {
        let leaves = model.leafModules()
        var replacements: [String: Module] = [:]
        for (path, module) in leaves.flattened() {
            guard let scales = weights[path + ".scales"],
                  let weight = weights[path + ".weight"] else { continue }
            if let linear = module as? Linear, let scale = weights[path + ".weight_scale_2"] {
                replacements[path] = NemotronNVFP4Linear(
                    weight: weight, scales: scales, scale: scale, bias: linear.bias)
            } else if let expert = module as? SwitchLinear {
                replacements[path] = QuantizedSwitchLinear(
                    expert, groupSize: 16, bits: 4, mode: .nvfp4)
            } else {
                throw NemotronTranscribeError.invalidCheckpoint("Unknown NVFP4 layer \(path)")
            }
        }
        // MLXNN recurses into layer arrays through dictionaries and replaces direct module arrays.
        func replace(_ item: NestedItem<String, Module>, path: String) -> (NestedItem<String, Module>, Bool) {
            switch item {
            case .none: return (.none, false)
            case .value:
                guard let module = replacements[path] else { return (.dictionary([:]), false) }
                return (.value(module), true)
            case .array(let items):
                let updated = items.enumerated().map { replace($0.element, path: "\(path).\($0.offset)") }
                guard updated.contains(where: { $0.1 }) else { return (.dictionary([:]), false) }
                let directModules = items.allSatisfy {
                    if case .value = $0 { return true }
                    return false
                }
                return (.array(updated.enumerated().map { index, result in
                    directModules && !result.1 ? items[index] : result.0
                }), true)
            case .dictionary(let items):
                var updated: [String: NestedItem<String, Module>] = [:]
                for (key, value) in items {
                    let (replacement, changed) = replace(value, path: path.isEmpty ? key : "\(path).\(key)")
                    if changed { updated[key] = replacement }
                }
                return (.dictionary(updated), !updated.isEmpty)
            }
        }
        try model.update(modules: ModuleChildren(item: replace(leaves.asItem(), path: "").0), verify: .none)
    }
}

private final class NemotronNVFP4Linear: Linear {
    let scales: MLXArray
    @ParameterInfo(key: "weight_scale_2") var factor: MLXArray

    init(weight: MLXArray, scales: MLXArray, scale: MLXArray, bias: MLXArray?) {
        self.scales = scales
        _factor.wrappedValue = scale
        super.init(weight: weight, bias: bias)
        freeze()
    }

    override var shape: (Int, Int) { (weight.dim(0), scales.dim(-1) * 16) }

    override func callAsFunction(_ input: MLXArray) -> MLXArray {
        let output = quantizedMM(
            input.asType(.float32), weight, scales: scales, biases: nil,
            groupSize: 16, bits: 4, mode: .nvfp4)
        let scaled = (output * factor).asType(input.dtype)
        return bias.map { scaled + $0 } ?? scaled
    }
}
