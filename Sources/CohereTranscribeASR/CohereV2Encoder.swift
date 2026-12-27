import MLX
import MLXNN

private final class CohereV2Subsampler: Module {
    let conv0: Conv2d
    let conv2: Conv2d
    let conv3: Conv2d
    let conv5: Conv2d
    let conv6: Conv2d
    @ModuleInfo(key: "linear") var projection: Linear

    init(_ config: CohereV2EncoderConfig) {
        let channels = config.subsamplingConvChannels
        let kernel = config.subsamplingConvKernelSize
        let stride = config.subsamplingConvStride
        conv0 = Conv2d(inputChannels: 1, outputChannels: channels, kernelSize: .init(kernel),
                       stride: .init(stride), padding: .init(kernel / 2))
        conv2 = Conv2d(inputChannels: channels, outputChannels: channels, kernelSize: .init(kernel),
                       stride: .init(stride), padding: .init(kernel / 2), groups: channels)
        conv3 = Conv2d(inputChannels: channels, outputChannels: channels, kernelSize: 1)
        conv5 = Conv2d(inputChannels: channels, outputChannels: channels, kernelSize: .init(kernel),
                       stride: .init(stride), padding: .init(kernel / 2), groups: channels)
        conv6 = Conv2d(inputChannels: channels, outputChannels: channels, kernelSize: 1)
        _projection.wrappedValue = Linear(
            channels * (config.numMelBins / config.subsamplingFactor), config.hiddenSize)
    }

    var inputDType: DType { conv0.weight.dtype }

    func callAsFunction(_ features: MLXArray) -> MLXArray {
        var frames = silu(conv0(features.transposed(0, 2, 1).expandedDimensions(axis: -1)))
        frames = silu(conv3(conv2(frames)))
        frames = silu(conv6(conv5(frames)))
        return projection(frames.transposed(0, 1, 3, 2).reshaped(frames.dim(0), frames.dim(1), -1))
    }
}

private final class CohereV2Convolution: Module {
    @ModuleInfo(key: "pointwise_conv1") var gate: Conv1d
    @ModuleInfo(key: "depthwise_conv") var depthwise: Conv1d
    @ModuleInfo(key: "pointwise_conv2") var output: Conv1d
    let norm: BatchNorm

    init(_ config: CohereV2EncoderConfig) {
        let width = config.hiddenSize
        let kernel = config.convKernelSize
        let bias = config.convolutionBias
        _gate.wrappedValue = Conv1d(inputChannels: width, outputChannels: 2 * width, kernelSize: 1, bias: bias)
        _depthwise.wrappedValue = Conv1d(
            inputChannels: width, outputChannels: width, kernelSize: kernel,
            padding: kernel / 2, groups: width, bias: bias)
        _output.wrappedValue = Conv1d(inputChannels: width, outputChannels: width, kernelSize: 1, bias: bias)
        norm = BatchNorm(featureCount: width)
    }

    func callAsFunction(_ input: MLXArray) -> MLXArray {
        let gated = gate(input).split(parts: 2, axis: -1)
        return output(silu(norm(depthwise(gated[0] * sigmoid(gated[1])))))
    }
}

private final class CohereV2EncoderLayer: Module {
    @ModuleInfo(key: "norm_feed_forward1") var firstNorm: RMSNorm
    @ModuleInfo(key: "feed_forward1") var firstFFN: CohereV2FeedForward
    @ModuleInfo(key: "norm_self_att") var attentionNorm: RMSNorm
    @ModuleInfo(key: "self_attn") var attention: CohereV2Attention
    @ModuleInfo(key: "norm_conv") var convolutionNorm: RMSNorm
    @ModuleInfo(key: "conv") var convolution: CohereV2Convolution
    @ModuleInfo(key: "norm_feed_forward2") var secondNorm: RMSNorm
    @ModuleInfo(key: "feed_forward2") var secondFFN: CohereV2FeedForward
    private let residualScale: Float

    init(_ config: CohereV2EncoderConfig) {
        let width = config.hiddenSize
        let heads = config.numAttentionHeads
        let eps = config.rmsNormEps
        residualScale = config.feedForwardResidualScale
        _firstNorm.wrappedValue = RMSNorm(dimensions: width, eps: eps)
        _firstFFN.wrappedValue = CohereV2FeedForward(
            width: width, intermediate: config.intermediateSize, bias: config.mlpBias)
        _attentionNorm.wrappedValue = RMSNorm(dimensions: width, eps: eps)
        _attention.wrappedValue = CohereV2Attention(
            width: width, heads: heads, kvHeads: heads, headDim: width / heads,
            epsilon: eps, rotaryBase: config.ropeParameters.ropeTheta,
            bias: config.attentionBias, outputBias: config.attentionOutputBias)
        _convolutionNorm.wrappedValue = RMSNorm(dimensions: width, eps: eps)
        _convolution.wrappedValue = CohereV2Convolution(config)
        _secondNorm.wrappedValue = RMSNorm(dimensions: width, eps: eps)
        _secondFFN.wrappedValue = CohereV2FeedForward(
            width: width, intermediate: config.intermediateSize, bias: config.mlpBias)
    }

    func callAsFunction(_ input: MLXArray) -> MLXArray {
        let first = input + residualScale * firstFFN(firstNorm(input))
        let normalized = attentionNorm(first)
        let attended = first + attention(normalized, keyValues: attention.keyValues(normalized))
        let convolved = attended + convolution(convolutionNorm(attended))
        return convolved + residualScale * secondFFN(secondNorm(convolved))
    }
}

final class CohereV2Encoder: Module {
    private let subsampler: CohereV2Subsampler
    private let layers: [CohereV2EncoderLayer]
    @ModuleInfo(key: "out_norm") var outputNorm: RMSNorm

    init(_ config: CohereV2EncoderConfig) {
        subsampler = CohereV2Subsampler(config)
        layers = (0..<config.numHiddenLayers).map { _ in CohereV2EncoderLayer(config) }
        _outputNorm.wrappedValue = RMSNorm(dimensions: config.hiddenSize, eps: config.rmsNormEps)
    }

    func callAsFunction(_ features: MLXArray) -> MLXArray {
        var states = subsampler(features.asType(subsampler.inputDType))
        for layer in layers {
            states = layer(states)
            eval(states)
        }
        return outputNorm(states)
    }
}
