import MLX
import MLXNN

final class CohereV2FeedForward: Module {
    @ModuleInfo(key: "gate_proj") var gate: Linear
    @ModuleInfo(key: "up_proj") var up: Linear
    @ModuleInfo(key: "down_proj") var down: Linear

    init(width: Int, intermediate: Int, bias: Bool) {
        _gate.wrappedValue = Linear(width, intermediate, bias: bias)
        _up.wrappedValue = Linear(width, intermediate, bias: bias)
        _down.wrappedValue = Linear(intermediate, width, bias: bias)
    }

    func callAsFunction(_ input: MLXArray) -> MLXArray {
        down(silu(gate(input)) * up(input))
    }
}

struct CohereV2KeyValues {
    let keys: MLXArray
    let values: MLXArray

    var length: Int { keys.dim(2) }

    func appending(_ other: Self) -> Self {
        Self(
            keys: concatenated([keys, other.keys], axis: 2),
            values: concatenated([values, other.values], axis: 2))
    }
}

final class CohereV2Attention: Module {
    @ModuleInfo(key: "q_proj") var query: Linear
    @ModuleInfo(key: "k_proj") var key: Linear
    @ModuleInfo(key: "v_proj") var value: Linear
    @ModuleInfo(key: "o_proj") var output: Linear
    @ModuleInfo(key: "q_norm") var queryNorm: RMSNorm
    @ModuleInfo(key: "k_norm") var keyNorm: RMSNorm

    private let heads: Int
    private let kvHeads: Int
    private let headDim: Int
    private let scale: Float
    private let rotary: RoPE?

    init(
        width: Int, heads: Int, kvHeads: Int, headDim: Int,
        epsilon: Float, rotaryBase: Float?, bias: Bool, outputBias: Bool
    ) {
        self.heads = heads
        self.kvHeads = kvHeads
        self.headDim = headDim
        scale = 1 / Float(headDim).squareRoot()
        rotary = rotaryBase.map { RoPE(dimensions: headDim, base: $0) }
        _query.wrappedValue = Linear(width, heads * headDim, bias: bias)
        _key.wrappedValue = Linear(width, kvHeads * headDim, bias: bias)
        _value.wrappedValue = Linear(width, kvHeads * headDim, bias: bias)
        _output.wrappedValue = Linear(heads * headDim, width, bias: outputBias)
        _queryNorm.wrappedValue = RMSNorm(dimensions: headDim, eps: epsilon)
        _keyNorm.wrappedValue = RMSNorm(dimensions: headDim, eps: epsilon)
    }

    func keyValues(_ source: MLXArray, offset: Int = 0) -> CohereV2KeyValues {
        let batch = source.dim(0)
        let length = source.dim(1)
        let k = keyNorm(key(source).reshaped(batch, length, kvHeads, headDim))
            .transposed(0, 2, 1, 3)
        let v = value(source).reshaped(batch, length, kvHeads, headDim)
            .transposed(0, 2, 1, 3)
        return CohereV2KeyValues(keys: rotary?(k, offset: offset) ?? k, values: v)
    }

    func callAsFunction(
        _ input: MLXArray, keyValues: CohereV2KeyValues, offset: Int = 0, causal: Bool = false
    ) -> MLXArray {
        let batch = input.dim(0)
        let length = input.dim(1)
        let q = queryNorm(query(input).reshaped(batch, length, heads, headDim))
            .transposed(0, 2, 1, 3)
        let attended = MLXFast.scaledDotProductAttention(
            queries: rotary?(q, offset: offset) ?? q,
            keys: keyValues.keys, values: keyValues.values,
            scale: scale, mask: causal ? .causal : .none)
        return output(attended.transposed(0, 2, 1, 3).reshaped(batch, length, heads * headDim))
    }
}
