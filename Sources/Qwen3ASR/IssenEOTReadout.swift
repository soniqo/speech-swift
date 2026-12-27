// Based on ISSEN-EOT's Apache-2.0 inference implementation.
import Foundation
import MLX
import MLXFast
import MLXNN

final class IssenEOTHead: Module {
    @ModuleInfo(key: "prosody_tap") var prosodyTap: IssenAcousticTap
    @ModuleInfo(key: "eou_pool") var audioPool: IssenAudioPool
    @ModuleInfo var readout: IssenEOTReadout
    @ParameterInfo(key: "answer_weight") var answerWeight: MLXArray
    @ParameterInfo(key: "answer_bias") var answerBias: MLXArray

    init(audioDim: Int, textDim: Int, audioTapCount: Int, textTapCount: Int) {
        self._prosodyTap.wrappedValue = IssenAcousticTap(dimensions: audioDim, depths: audioTapCount)
        self._audioPool.wrappedValue = IssenAudioPool(dimensions: audioDim)
        self._readout.wrappedValue = IssenEOTReadout(dimensions: textDim, depths: textTapCount)
        self._answerWeight.wrappedValue = MLXArray.zeros([textDim], dtype: .bfloat16)
        self._answerBias.wrappedValue = MLXArray(Float(0))
        super.init()
    }

    func callAsFunction(
        acousticStates: MLXArray,
        sequence: MLXArray,
        textTaps: [MLXArray],
        prosody: [Float]
    ) -> MLXArray {
        let last = sequence[0..., sequence.dim(1) - 1, 0...]
        let base = matmul(last, answerWeight).asType(.float32) + answerBias
        let delta = readout(
            sequence: sequence, depthStates: textTaps + [last],
            audioFeatures: audioPool(acousticStates), prosody: MLXArray(prosody, [1, prosody.count]))
        return base + delta
    }
}

final class IssenAcousticTap: Module {
    @ModuleInfo var norms: [LayerNorm]
    @ModuleInfo var proj: Linear
    @ParameterInfo(key: "layer_scale") var scale: MLXArray

    init(dimensions: Int, depths: Int) {
        self._norms.wrappedValue = (0..<depths).map { _ in LayerNorm(dimensions: dimensions) }
        self._proj.wrappedValue = Linear(depths * dimensions, dimensions)
        self._scale.wrappedValue = MLXArray.zeros([dimensions])
        super.init()
    }

    func callAsFunction(_ top: MLXArray, taps: [MLXArray]) -> MLXArray {
        let normalized = zip(norms, taps).map { norm, tap in norm(tap.asType(.float32)) }
        let delta = proj(concatenated(normalized, axis: -1)) * scale
        return top + delta.asType(top.dtype)
    }
}

final class IssenAudioPool: Module {
    let dimensions: Int
    @ModuleInfo var norm: LayerNorm
    @ParameterInfo(key: "tail_q") var tailQueries: MLXArray
    @ParameterInfo(key: "body_q") var bodyQueries: MLXArray
    @ModuleInfo(key: "tail_proj") var tailProjection: Linear
    @ModuleInfo(key: "body_proj") var bodyProjection: Linear
    @ModuleInfo var fuse: Sequential

    init(dimensions: Int) {
        self.dimensions = dimensions
        self._norm.wrappedValue = LayerNorm(dimensions: dimensions)
        self._tailQueries.wrappedValue = MLXArray.zeros([4, dimensions])
        self._bodyQueries.wrappedValue = MLXArray.zeros([2, dimensions])
        self._tailProjection.wrappedValue = Linear(4 * dimensions, 256)
        self._bodyProjection.wrappedValue = Linear(2 * dimensions, 256)
        self._fuse.wrappedValue = Sequential(layers: [Linear(512, 256), GELU(), LayerNorm(dimensions: 256)])
        super.init()
    }

    func callAsFunction(_ states: MLXArray) -> MLXArray {
        let sequence = norm(states.asType(.float32))
        let tailStart = max(0, sequence.dim(0) - 16)
        let tail = sequence[tailStart..., 0...]
        let body = tailStart == 0 ? sequence : sequence[max(0, tailStart - 48)..<tailStart, 0...]
        let tailFeatures = tailProjection(pool(tail, queries: tailQueries))
        let bodyFeatures = bodyProjection(pool(body, queries: bodyQueries))
        return fuse(concatenated([tailFeatures, tailFeatures - bodyFeatures], axis: -1))
    }

    private func pool(_ states: MLXArray, queries: MLXArray) -> MLXArray {
        let scores = matmul(queries, states.transposed()) / sqrt(Float(dimensions))
        return matmul(softmax(scores, axis: -1), states).reshaped(1, -1)
    }
}

final class IssenSequencePool: Module {
    private let heads = 4
    private let headDim = 64
    @ModuleInfo(key: "norm_q") var queryNorm: LayerNorm
    @ModuleInfo(key: "norm_kv") var keyValueNorm: LayerNorm
    @ModuleInfo(key: "q_proj") var queryProjection: Linear
    @ModuleInfo(key: "k_proj") var keyProjection: Linear
    @ModuleInfo(key: "v_proj") var valueProjection: Linear
    @ModuleInfo(key: "out_proj") var outputProjection: Sequential

    init(dimensions: Int) {
        self._queryNorm.wrappedValue = LayerNorm(dimensions: dimensions)
        self._keyValueNorm.wrappedValue = LayerNorm(dimensions: dimensions)
        self._queryProjection.wrappedValue = Linear(dimensions, 256, bias: false)
        self._keyProjection.wrappedValue = Linear(dimensions, 256, bias: false)
        self._valueProjection.wrappedValue = Linear(dimensions, 256, bias: false)
        self._outputProjection.wrappedValue = Sequential(layers: [
            Linear(256, 256), GELU(), LayerNorm(dimensions: 256),
        ])
        super.init()
    }

    func callAsFunction(_ last: MLXArray, sequence: MLXArray) -> MLXArray {
        let query = queryProjection(queryNorm(last.asType(.float32))).reshaped(1, heads, 1, headDim)
        let normalized = keyValueNorm(sequence.asType(.float32))
        let keys = keyProjection(normalized).reshaped(1, -1, heads, headDim).transposed(0, 2, 1, 3)
        let values = valueProjection(normalized).reshaped(1, -1, heads, headDim).transposed(0, 2, 1, 3)
        let attended = MLXFast.scaledDotProductAttention(
            queries: query, keys: keys, values: values, scale: 1 / sqrt(Float(headDim)), mask: nil)
        return outputProjection(attended.reshaped(1, heads * headDim))
    }
}

final class IssenEOTReadout: Module {
    @ModuleInfo(key: "llm_norms") var norms: [LayerNorm]
    @ModuleInfo(key: "seq_pool") var sequencePool: IssenSequencePool
    @ModuleInfo(key: "dsp_mlp") var dspMLP: Sequential
    @ModuleInfo var shared: Sequential
    @ModuleInfo(key: "eot_head") var eot: Linear

    init(dimensions: Int, depths: Int) {
        self._norms.wrappedValue = (0..<depths).map { _ in LayerNorm(dimensions: dimensions) }
        self._sequencePool.wrappedValue = IssenSequencePool(dimensions: dimensions)
        self._dspMLP.wrappedValue = Sequential(layers: [
            LayerNorm(dimensions: 16), Linear(16, 64), GELU(), Linear(64, 64), LayerNorm(dimensions: 64),
        ])
        self._shared.wrappedValue = Sequential(layers: [
            Linear(dimensions * depths + 256 + 256 + 64, 512), Identity(), GELU(), Linear(512, 384), GELU(),
        ])
        self._eot.wrappedValue = Linear(384, 1)
        super.init()
    }

    func callAsFunction(
        sequence: MLXArray,
        depthStates: [MLXArray],
        audioFeatures: MLXArray,
        prosody: MLXArray
    ) -> MLXArray {
        let depthFeatures = zip(norms, depthStates).map { norm, state in norm(state.asType(.float32)) }
        let pooled = sequencePool(depthStates[norms.count - 1], sequence: sequence)
        let features = concatenated(depthFeatures + [pooled, audioFeatures, dspMLP(prosody)], axis: -1)
        return eot(shared(features)).squeezed(axis: -1)
    }
}
