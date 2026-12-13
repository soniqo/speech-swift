import MLX
import MLXNN

struct CohereV2DecoderCache {
    var tokens: CohereV2KeyValues?
    let audio: CohereV2KeyValues
}

private final class CohereV2DecoderLayer: Module {
    @ModuleInfo(key: "input_layernorm") var selfNorm: RMSNorm
    @ModuleInfo(key: "self_attn") var selfAttention: CohereV2Attention
    @ModuleInfo(key: "post_attention_layernorm") var crossNorm: RMSNorm
    @ModuleInfo(key: "encoder_attn") var crossAttention: CohereV2Attention
    @ModuleInfo(key: "final_layernorm") var ffnNorm: RMSNorm
    @ModuleInfo(key: "mlp") var feedForward: CohereV2FeedForward

    init(_ config: CohereV2DecoderConfig) {
        let width = config.hiddenSize
        let heads = config.numAttentionHeads
        let eps = config.rmsNormEps
        _selfNorm.wrappedValue = RMSNorm(dimensions: width, eps: eps)
        _selfAttention.wrappedValue = CohereV2Attention(
            width: width, heads: heads, kvHeads: config.numKeyValueHeads, headDim: config.headDim,
            epsilon: eps, rotaryBase: config.ropeParameters.ropeTheta,
            bias: config.attentionBias, outputBias: config.attentionBias)
        _crossNorm.wrappedValue = RMSNorm(dimensions: width, eps: eps)
        _crossAttention.wrappedValue = CohereV2Attention(
            width: width, heads: heads, kvHeads: heads, headDim: config.headDim,
            epsilon: eps, rotaryBase: nil, bias: config.attentionBias, outputBias: config.attentionBias)
        _ffnNorm.wrappedValue = RMSNorm(dimensions: width, eps: eps)
        _feedForward.wrappedValue = CohereV2FeedForward(
            width: width, intermediate: config.intermediateSize, bias: config.mlpBias)
    }

    func callAsFunction(_ input: MLXArray, cache: inout CohereV2DecoderCache) -> MLXArray {
        let normalized = selfNorm(input)
        let offset = cache.tokens?.length ?? 0
        let current = selfAttention.keyValues(normalized, offset: offset)
        let combined = cache.tokens?.appending(current) ?? current
        cache.tokens = combined
        let attended = input + selfAttention(
            normalized, keyValues: combined, offset: offset, causal: input.dim(1) > 1)
        let cross = attended + crossAttention(crossNorm(attended), keyValues: cache.audio)
        return cross + feedForward(ffnNorm(cross))
    }
}

final class CohereV2Decoder: Module {
    @ModuleInfo(key: "embed_tokens") var embedding: Embedding
    @ModuleInfo(key: "layers") private var layers: [CohereV2DecoderLayer]
    let norm: RMSNorm
    @ModuleInfo(key: "proj") var bridge: Linear

    init(_ config: CohereV2DecoderConfig) {
        norm = RMSNorm(dimensions: config.hiddenSize, eps: config.rmsNormEps)
        _embedding.wrappedValue = Embedding(
            embeddingCount: config.vocabSize, dimensions: config.hiddenSize)
        _layers.wrappedValue = (0..<config.numHiddenLayers).map { _ in CohereV2DecoderLayer(config) }
        _bridge.wrappedValue = Linear(config.encoderHiddenSize, config.hiddenSize, bias: false)
    }

    func makeCache(encoderStates: MLXArray) -> [CohereV2DecoderCache] {
        let audio = bridge(encoderStates)
        return layers.map { CohereV2DecoderCache(audio: $0.crossAttention.keyValues(audio)) }
    }

    func nextToken(_ ids: MLXArray, cache: inout [CohereV2DecoderCache]) -> Int {
        var x = embedding(ids)
        for index in layers.indices {
            x = layers[index](x, cache: &cache[index])
        }
        return embedding.asLinear(norm(x)[0, -1]).argMax(axis: -1).item(Int.self)
    }
}
