import MLX

/// Decoder state for a context that several `transcribe` calls share.
///
/// Pass it in ``Qwen3DecodingOptions/contextPrefix`` together with the full
/// context. Each call reuses the leading tokens the two have in common and
/// computes the rest.
public struct Qwen3ContextPrefix: @unchecked Sendable {
    /// MLX picks its quantized kernel by input length, and the kernels round
    /// differently. `get_qmv_batch_limit` in MLX returns at most 33.
    static let minimumTokensForMatchingKernel = 33

    let tokenIds: [Int32]
    let layerCaches: [(MLXArray, MLXArray)]
    private weak var decoder: QuantizedTextModel?

    init(tokenIds: [Int32], layerCaches: [(MLXArray, MLXArray)], decoder: QuantizedTextModel) {
        self.tokenIds = tokenIds
        self.layerCaches = layerCaches
        self.decoder = decoder
    }

    /// Memory held until the prefix is released.
    public var byteCount: Int {
        layerCaches.reduce(0) { $0 + $1.0.nbytes + $1.1.nbytes }
    }

    func reusableState(
        textBeforeAudio: ArraySlice<Int32>, tokenCountWithAudio: Int, decoder: QuantizedTextModel
    ) -> (tokenCount: Int, layerCaches: [(MLXArray, MLXArray)])? {
        guard self.decoder === decoder else { return nil }
        let reusedTokenCount = min(
            Self.sharedTokenCount(tokenIds[...], textBeforeAudio),
            tokenCountWithAudio - Self.minimumTokensForMatchingKernel)
        guard reusedTokenCount >= Self.minimumTokensForMatchingKernel else { return nil }
        guard reusedTokenCount < tokenIds.count else { return (reusedTokenCount, layerCaches) }
        return (
            reusedTokenCount,
            layerCaches.map { keys, values in
                (keys[0..., 0..., 0..<reusedTokenCount, 0...], values[0..., 0..., 0..<reusedTokenCount, 0...])
            }
        )
    }

    static func sharedTokenCount(_ first: ArraySlice<Int32>, _ second: ArraySlice<Int32>) -> Int {
        zip(first, second).prefix { $0 == $1 }.count
    }
}

public extension Qwen3ASRModel {
    /// Reads `context` once so later `transcribe` calls can reuse it.
    ///
    /// Returns `nil` when `context` is too short to reuse or the model is not loaded.
    func makeContextPrefix(_ context: String) -> Qwen3ContextPrefix? {
        guard isLoaded, !context.isEmpty, let textDecoder, let tokenizer else { return nil }
        let tokenIds = Self.buildPromptTokenIds(
            language: nil, context: context, tokenizer: tokenizer
        ).prefix
        guard tokenIds.count >= Qwen3ContextPrefix.minimumTokensForMatchingKernel else { return nil }
        defer {
            StreamOrDevice.default.stream.synchronize()
            Memory.clearCache()
        }
        let (_, layerCaches) = textDecoder(inputIds: MLXArray(tokenIds).expandedDimensions(axis: 0))
        eval(layerCaches.flatMap { [$0.0, $0.1] })
        return Qwen3ContextPrefix(tokenIds: tokenIds, layerCaches: layerCaches, decoder: textDecoder)
    }
}
