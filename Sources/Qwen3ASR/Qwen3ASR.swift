import Foundation
import MLXCommon
import MLX
import MLXNN
import MLXFast
import AudioCommon

/// Optional decoder tunables for `Qwen3ASRModel.transcribe(audio:options:)`.
///
/// Defaults match the historical greedy behaviour of `transcribe(audio:)`
/// so existing callers see zero change. Tune these when greedy decoding
/// collapses onto a single token (typical on silence or ambiguous phonemes).
///
/// The struct also carries the "long-input auto-escalation" knobs used by
/// the public `transcribe(...)` entry points to bound greedy degeneration
/// on >15 s audio without affecting short-clip behaviour. See
/// `adaptedFor(audioDurationSeconds:)`.
public struct Qwen3DecodingOptions: Sendable {
    /// Cap on decoder output per chunk.
    public var maxTokens: Int = 448

    /// Optional language hint ("en", "zh", …). `nil` = auto-detect.
    public var language: String?

    /// Context hint prepended to the decoder prompt.
    public var context: String?

    /// Saved decoder state for the start of `context`, from
    /// `Qwen3ASRModel.makeContextPrefix(_:)`. `context` must still hold the
    /// full text. The batched greedy decoder ignores this.
    public var contextPrefix: Qwen3ContextPrefix?

    /// HuggingFace-style repetition penalty. Divides the logits of tokens
    /// already generated this chunk by this factor before `argMax`.
    /// `1.0` disables; `1.1`–`1.3` is the common tuning range.
    public var repetitionPenalty: Float = 1.0

    /// If > 0, masks any next-token whose emission would form a repeated
    /// n-gram of this size. `0` disables.
    public var noRepeatNgramSize: Int = 0

    /// `0` = greedy (argmax). `> 0` = sample with this temperature via
    /// Gumbel-max. Higher = more random.
    public var temperature: Float = 0.0

    /// Prefer these phrases during MLX decoding. A nil or empty set has no effect.
    public var hotwords: HotwordSet?

    /// Adaptive decoding threshold. When the input audio is longer than this
    /// many seconds AND the caller has left `noRepeatNgramSize` at 0 (the
    /// default greedy path), the public `transcribe(...)` entry points
    /// auto-escalate `noRepeatNgramSize` to `longInputNoRepeatNgramSize`
    /// before forwarding into `generateText`. This bounds the 0.6B
    /// greedy-decode degeneration observed on long-form audio without
    /// affecting short clips. Set to `.infinity` to disable entirely.
    public var longInputThresholdSeconds: Double = 15.0

    /// n-gram size applied by the long-input auto-escalation path. Only
    /// used when the threshold above triggers AND the caller hasn't
    /// already set a custom `noRepeatNgramSize`. 3 mirrors the slow-path
    /// default in `E2EQwen3DecodingOptionsTests`.
    public var longInputNoRepeatNgramSize: Int = 3

    public init(
        maxTokens: Int = 448,
        language: String? = nil,
        context: String? = nil,
        hotwords: HotwordSet? = nil,
        repetitionPenalty: Float = 1.0,
        noRepeatNgramSize: Int = 0,
        temperature: Float = 0.0,
        longInputThresholdSeconds: Double = 15.0,
        longInputNoRepeatNgramSize: Int = 3,
        contextPrefix: Qwen3ContextPrefix? = nil
    ) {
        self.maxTokens = maxTokens
        self.language = language
        self.context = context
        self.hotwords = hotwords
        self.repetitionPenalty = repetitionPenalty
        self.noRepeatNgramSize = noRepeatNgramSize
        self.temperature = temperature
        self.longInputThresholdSeconds = longInputThresholdSeconds
        self.longInputNoRepeatNgramSize = longInputNoRepeatNgramSize
        self.contextPrefix = contextPrefix
    }

    /// Length-gated auto-escalation. Returns a copy with
    /// `noRepeatNgramSize` bumped to `longInputNoRepeatNgramSize` IFF
    ///   1. `audioDurationSeconds > longInputThresholdSeconds`, AND
    ///   2. the caller left `noRepeatNgramSize` at 0 (default greedy), AND
    ///   3. `longInputNoRepeatNgramSize > 0` (escalation not disabled).
    /// Otherwise returns `self` unchanged.
    ///
    /// Any caller that has explicitly tuned `noRepeatNgramSize` — including
    /// setting it to a non-3 value — is honoured. This preserves the
    /// fast-path / slow-path routing semantics in `isGreedyFastPath`.
    func adaptedFor(audioDurationSeconds: Double) -> Qwen3DecodingOptions {
        guard audioDurationSeconds > longInputThresholdSeconds,
              noRepeatNgramSize == 0,
              longInputNoRepeatNgramSize > 0 else {
            return self
        }
        var copy = self
        copy.noRepeatNgramSize = longInputNoRepeatNgramSize
        return copy
    }
}

/// Special token IDs for Qwen3-ASR
public struct Qwen3ASRTokens: Sendable {
    public static let audioTokenId = 151676        // <|audio_pad|>
    public static let audioStartTokenId = 151669   // <|audio_start|>
    public static let audioEndTokenId = 151670     // <|audio_end|>
    public static let eosTokenId = 151645          // <|im_end|>
    public static let padTokenId = 151643          // <|endoftext|>
    public static let imStartTokenId = 151644      // <|im_start|>
    public static let imEndTokenId = 151645        // <|im_end|>
    public static let timestampTokenId = 151705    // <|timestamp|>
    public static let asrTextTokenId = 151704      // <asr_text>
    public static let newlineTokenId = 198         // \n
    public static let systemTokenId = 8948         // system
    public static let userTokenId = 872            // user
    public static let assistantTokenId = 77091     // assistant
}

/// Main Qwen3-ASR model for speech recognition.
///
/// - Warning: This class is not thread-safe. Create separate instances for concurrent use.
public class Qwen3ASRModel {
    /// Default HuggingFace model identifier — the 0.6B 4-bit MLX bundle.
    /// Mirrors `ASRModelSize.small.modelId`; kept as a top-level constant so
    /// the AudioServer registry and other call sites have a single SSOT.
    public static let defaultModelId = "aufklarer/Qwen3-ASR-0.6B-MLX-4bit"

    /// 1.7B 8-bit MLX bundle — higher-capacity sibling of the default.
    public static let largeModelId = "aufklarer/Qwen3-ASR-1.7B-MLX-8bit"

    /// Oruk Fourier 2B (CC BY-NC 4.0) English-specialized Qwen3-ASR 1.7B post-training.
    /// MLX 8-bit weights live under `orukFourier2BSubfolder` inside the canonical HF repo.
    public static let orukFourier2BModelId = "oruk/oruk-fourier-2b"
    public static let orukFourier2BSubfolder = "mlx/8bit"

    /// CoreML-packaged variant for Neural Engine deployment.
    public static let coreMLModelId = "aufklarer/Qwen3-ASR-CoreML"

    public let audioEncoder: Qwen3AudioEncoder
    public let featureExtractor: WhisperFeatureExtractor
    public var textDecoder: QuantizedTextModel?

    /// Tokenizer for decoding output tokens
    private(set) var tokenizer: Qwen3Tokenizer?

    /// Text decoder config
    public let textConfig: TextDecoderConfig

    /// Whether the model weights are loaded and ready for inference.
    var _isLoaded = true

    /// Registration in the shared cache-budget coordinator. Released by
    /// `unload()` or automatically when this model is destroyed.
    var mlxCacheLimitLease: Qwen3ASRCacheLimitCoordinator.Lease? = MLXCacheLimitCoordinator.shared.acquireDefault()

    init(
        audioConfig: Qwen3AudioEncoderConfig = .default,
        textConfig: TextDecoderConfig = .small
    ) {
        self.audioEncoder = Qwen3AudioEncoder(config: audioConfig)
        self.featureExtractor = WhisperFeatureExtractor()
        self.textConfig = textConfig
        // Text decoder will be initialized when loading weights
        self.textDecoder = nil
    }

    /// Set tokenizer for text decoding
    func setTokenizer(_ tokenizer: Qwen3Tokenizer) {
        self.tokenizer = tokenizer
    }

    /// Initialize text decoder (called after loading)
    func initializeTextDecoder() {
        self.textDecoder = QuantizedTextModel(config: textConfig)
    }

    // MARK: - Batched Transcription

    /// Transcribe multiple audio chunks in a single batched decoder pass.
    ///
    /// For greedy decoding (default options) this amortises decoder weight
    /// loads across `B` independent token streams on the MLX/GPU backend.
    ///
    /// Non-greedy options fall back to serial per-chunk decoding.
    public func transcribeBatch(
        audios: [[Float]],
        sampleRate: Int = 16000,
        language: String? = nil,
        maxTokens: Int? = nil,
        context: String? = nil,
        options: Qwen3DecodingOptions = Qwen3DecodingOptions()
    ) -> [String] {
        if audios.isEmpty { return [] }

        let resolvedOptions = Self.resolveBatchDecodingOptions(
            language: language, maxTokens: maxTokens, context: context, options: options
        )

        guard Self.isGreedyFastPath(resolvedOptions) else {
            return audios.map { transcribe(audio: $0, sampleRate: sampleRate, options: resolvedOptions) }
        }

        guard let textDecoder = textDecoder else {
            return audios.map { transcribe(audio: $0, sampleRate: sampleRate, options: resolvedOptions) }
        }

        let embedsPairs: [(embeds: MLXArray, seqLen: Int)] = audios.map { audio in
            let mel = featureExtractor.process(audio, sampleRate: sampleRate)
            let batched = mel.expandedDimensions(axis: 0)
            var ae = audioEncoder(batched)
            ae = ae.expandedDimensions(axis: 0)
            return (ae, ae.dim(1))
        }

        guard Self.isExperimentalBatchedDecodeEnabled() else {
            return generateTextBatchedBulkSync(
                audioEmbedsBatch: embedsPairs,
                textDecoder: textDecoder,
                language: resolvedOptions.language,
                maxTokens: resolvedOptions.maxTokens,
                context: resolvedOptions.context
            )
        }

        // Bucket by encoder sequence length. The batched decoder currently
        // requires equal-length prefill so cache offsets stay uniform across
        // rows; mixed-duration inputs are split into independent buckets and
        // restored to the caller's original order.
        let seqLenBatches = Self.makeSeqLenBatches(
            seqLens: embedsPairs.map(\.seqLen),
            maxBatchSize: embedsPairs.count
        )
        var results = Array(repeating: "", count: embedsPairs.count)
        for indices in seqLenBatches {
            if indices.count == 1, let index = indices.first {
                let pair = embedsPairs[index]
                results[index] = generateText(
                    audioEmbeds: pair.embeds,
                    textDecoder: textDecoder,
                    language: resolvedOptions.language,
                    maxTokens: resolvedOptions.maxTokens,
                    context: resolvedOptions.context,
                    decodingOptions: resolvedOptions,
                    checkCancellation: {}
                )
                continue
            }

            let bucketPairs = indices.map { embedsPairs[$0] }
            let bucketResults = generateTextBatched(
                audioEmbedsBatch: bucketPairs,
                textDecoder: textDecoder,
                language: resolvedOptions.language,
                maxTokens: resolvedOptions.maxTokens,
                context: resolvedOptions.context
            )
            for (index, text) in zip(indices, bucketResults) {
                results[index] = text
            }
        }
        return results
    }

    /// Transcribe audio to text with explicit decoder options.
    ///
    /// The legacy `transcribe(audio:sampleRate:language:maxTokens:context:)`
    /// overload below forwards into this path with default (greedy) options.
    ///
    /// Long-input adaptive decoding: before forwarding into `generateText`,
    /// `options.adaptedFor(audioDurationSeconds:)` is applied. On audio
    /// longer than `options.longInputThresholdSeconds` (default 15 s) AND
    /// when the caller hasn't customized `noRepeatNgramSize`, the options
    /// are escalated to engage the no-repeat-n-gram slow path. Short clips
    /// are unaffected; explicit caller settings are honoured.
    ///
    /// Returns an empty string on a reported MLX error. Use
    /// `transcribeThrowing` to distinguish a failure from silence.
    public func transcribe(
        audio: [Float],
        sampleRate: Int = 16000,
        options: Qwen3DecodingOptions
    ) -> String {
        do {
            return try transcribe(
                audio: audio, sampleRate: sampleRate, options: options,
                checkCancellation: {})
        } catch {
            // Diagnostics must never become part of a transcript.
            AudioLog.inference.error(
                "Qwen3-ASR transcription failed: \(error.localizedDescription, privacy: .private)")
            return ""
        }
    }

    /// Throwing entry point that validates model readiness and cooperatively
    /// observes cancellation using the native cancellation-aware decoder.
    /// Propagates MLX errors reported during single-recording inference.
    public func transcribeThrowing(
        audio: [Float],
        sampleRate: Int = 16000,
        options: Qwen3DecodingOptions = Qwen3DecodingOptions()
    ) throws -> String {
        try Task.checkCancellation()
        guard _isLoaded, textDecoder != nil, tokenizer != nil else {
            throw AudioModelError.inferenceFailed(operation: "transcribe", reason: "Model is not loaded")
        }
        return try transcribeCheckingCancellation(
            audio: audio, sampleRate: sampleRate, options: options)
    }

    /// Cancellation-aware transcription for async callers.
    ///
    /// Decodes exactly like `transcribe(audio:sampleRate:options:)` but
    /// observes Swift task cancellation at cooperative checkpoints: before
    /// feature extraction, before the audio encoder, before decoder prefill,
    /// and before every decoder step on both the greedy and the
    /// repetition-aware paths. Once cancellation is observed, this throws
    /// `CancellationError` instead of returning a partial transcript. MLX
    /// work already in flight completes first, so cancellation latency is
    /// bounded by one encoder/prefill evaluation or one token step.
    ///
    /// The synchronous `transcribe` overloads keep their non-throwing
    /// contract and are not task-cancellation entry points. Use this method
    /// from request-scoped tasks (HTTP handlers, WebSocket sessions, UI
    /// tasks) where an abandoned request should release the GPU promptly.
    public func transcribeCheckingCancellation(
        audio: [Float],
        sampleRate: Int = 16000,
        options: Qwen3DecodingOptions = Qwen3DecodingOptions()
    ) throws -> String {
        try transcribe(
            audio: audio, sampleRate: sampleRate, options: options,
            checkCancellation: { try Task.checkCancellation() })
    }

    /// Shared implementation behind the synchronous and the
    /// cancellation-aware entry points. `checkCancellation` is invoked at
    /// each cooperative checkpoint; the synchronous API passes a no-op.
    private func transcribe(
        audio: [Float],
        sampleRate: Int,
        options: Qwen3DecodingOptions,
        checkCancellation: () throws -> Void
    ) throws -> String {
        try checkCancellation()
        let durationSeconds = sampleRate > 0
            ? Double(audio.count) / Double(sampleRate)
            : 0.0
        let effective = options.adaptedFor(audioDurationSeconds: durationSeconds)

        // Scope MLX's handler to this call. It can surface errors reported
        // through MLX, but cannot intercept native faults such as SIGSEGV.
        return try withError { errors in
            let melFeatures = featureExtractor.process(audio, sampleRate: sampleRate)
            try errors.check()
            try checkCancellation()
            let batchedFeatures = melFeatures.expandedDimensions(axis: 0)
            var audioEmbeds = audioEncoder(batchedFeatures)
            try errors.check()
            audioEmbeds = audioEmbeds.expandedDimensions(axis: 0)
            guard let textDecoder = textDecoder else {
                let shape = audioEmbeds.shape
                return "[Audio encoded: \(shape)] - Text decoder not loaded"
            }
            return try generateText(
                audioEmbeds: audioEmbeds,
                textDecoder: textDecoder,
                language: effective.language,
                maxTokens: effective.maxTokens,
                context: effective.context,
                decodingOptions: effective,
                checkMLX: errors.check,
                checkCancellation: checkCancellation
            )
        }
    }

    /// Transcribe audio to text
    ///
    /// Uses the same adaptive decoding and MLX error handling as the options overload.
    public func transcribe(
        audio: [Float],
        sampleRate: Int = 16000,
        language: String? = nil,
        maxTokens: Int = 448,
        context: String? = nil
    ) -> String {
        transcribe(
            audio: audio, sampleRate: sampleRate,
            options: Qwen3DecodingOptions(
                maxTokens: maxTokens, language: language, context: context))
    }

    /// Generate text from audio embeddings.
    ///
    /// When `decodingOptions` is supplied, the decoder loop applies an
    /// HF-style repetition penalty, an optional no-repeat n-gram mask, and
    /// optional temperature sampling before each token selection. With the
    /// default `Qwen3DecodingOptions()` (repetition=1.0, no-repeat=0,
    /// temperature=0) behaviour is bit-identical to plain greedy.
    ///
    /// `checkCancellation` is invoked before decoder prefill and forwarded
    /// to the decoder loop, which invokes it before each token's work is
    /// submitted. Synchronous callers pass a no-op closure.
    ///
    /// Single-input transcription entry points share this decoder. Clear
    /// reusable MLX buffers on return or cancellation so a long-running
    /// process releases its scratch pool between requests.
    func generateText(
        audioEmbeds: MLXArray,
        textDecoder: QuantizedTextModel,
        language: String?,
        maxTokens: Int,
        context: String? = nil,
        decodingOptions: Qwen3DecodingOptions = Qwen3DecodingOptions(),
        checkMLX: (() throws -> Void)? = nil,
        checkCancellation: () throws -> Void
    ) rethrows -> String {
        defer {
            // Speculative greedy work can still be running at EOS or
            // cancellation. Wait for its buffers to become reusable before
            // clearing the pool, after the decoder's local arrays are gone.
            StreamOrDevice.default.stream.synchronize()
            Memory.clearCache()
        }
        return try generateTextImpl(
            audioEmbeds: audioEmbeds, textDecoder: textDecoder,
            language: language, maxTokens: maxTokens, context: context,
            decodingOptions: decodingOptions, checkMLX: checkMLX,
            checkCancellation: checkCancellation)
    }

    private func generateTextImpl(
        audioEmbeds: MLXArray,
        textDecoder: QuantizedTextModel,
        language: String?,
        maxTokens: Int,
        context: String?,
        decodingOptions: Qwen3DecodingOptions,
        checkMLX: (() throws -> Void)?,
        checkCancellation: () throws -> Void
    ) rethrows -> String {
        let T = Qwen3ASRTokens.self
        let numAudioTokens = audioEmbeds.dim(1)
        var inputIds: [Int32] = []

        // <|im_start|>system\n{context}<|im_end|>\n
        inputIds.append(contentsOf: [T.imStartTokenId, T.systemTokenId, T.newlineTokenId].map { Int32($0) })
        if let context = context, !context.isEmpty, let tokenizer = tokenizer {
            let contextTokens = tokenizer.encode(context)
            inputIds.append(contentsOf: contextTokens.map { Int32($0) })
        }
        inputIds.append(contentsOf: [T.imEndTokenId, T.newlineTokenId].map { Int32($0) })

        // <|im_start|>user\n<|audio_start|>
        inputIds.append(contentsOf: [T.imStartTokenId, T.userTokenId, T.newlineTokenId, T.audioStartTokenId].map { Int32($0) })

        // <|audio_pad|> * numAudioTokens (placeholder tokens that will be replaced)
        let audioStartIndex = inputIds.count
        for _ in 0..<numAudioTokens {
            inputIds.append(Int32(T.audioTokenId))
        }
        let audioEndIndex = inputIds.count

        // <|audio_end|><|im_end|>\n
        inputIds.append(contentsOf: [T.audioEndTokenId, T.imEndTokenId, T.newlineTokenId].map { Int32($0) })

        // <|im_start|>assistant\n
        inputIds.append(contentsOf: [T.imStartTokenId, T.assistantTokenId, T.newlineTokenId].map { Int32($0) })

        // Add language hint if specified, then always add <asr_text>. Without
        // <asr_text>, the model doesn't know it should transcribe. Without a
        // language hint, the model auto-detects and prepends "language XX".
        if let lang = language, let tokenizer = tokenizer {
            let langPrefix = "language \(lang)"
            let langTokens = tokenizer.encode(langPrefix)
            inputIds.append(contentsOf: langTokens.map { Int32($0) })
        }
        inputIds.append(Int32(T.asrTextTokenId))

        // Get text embeddings for all tokens
        let inputIdsTensor = MLXArray(inputIds).expandedDimensions(axis: 0)
        var inputEmbeds = textDecoder.embedTokens(inputIdsTensor)

        // Replace audio_pad token positions with actual audio embeddings
        let audioEmbedsTyped = audioEmbeds.asType(inputEmbeds.dtype)
        let beforeAudio = inputEmbeds[0..., 0..<audioStartIndex, 0...]
        let afterAudio = inputEmbeds[0..., audioEndIndex..., 0...]

        inputEmbeds = concatenated([beforeAudio, audioEmbedsTyped, afterAudio], axis: 1)
        try checkMLX?()

        // Initialize KV cache
        var cache: [(MLXArray, MLXArray)]? = nil
        if let reused = decodingOptions.contextPrefix?.reusableState(
            textBeforeAudio: inputIds[..<audioStartIndex], tokenCountWithAudio: inputEmbeds.dim(1),
            decoder: textDecoder)
        {
            cache = reused.layerCaches
            inputEmbeds = inputEmbeds[0..., reused.tokenCount..., 0...]
        }

        // First pass: process the full input embeddings
        try checkCancellation()
        let (hiddenStates, newCache) = textDecoder(inputsEmbeds: inputEmbeds, cache: cache)
        try checkMLX?()
        cache = newCache

        // Get logits from the last position using embedding as LM head (tied weights)
        let seqLen = hiddenStates.dim(1)
        let lastHidden = hiddenStates[0..., (seqLen-1)..<seqLen, 0...]
        let logits = textDecoder.embedTokens.asLinear(lastHidden)

        // Greedy fast path uses a double-buffered asyncEval decode loop that
        // overlaps the GPU forward pass for token N+1 with the host-side
        // bookkeeping (EOS check + Swift array append) for token N. The
        // legacy slow path stays on the per-token CPU sync because it pulls
        // the full logits tensor to CPU for repetition / n-gram / temperature
        // manipulation, which would defeat the overlap.
        try checkMLX?()
        let generatedTokens: [Int32]
        if Self.isGreedyFastPath(decodingOptions) {
            generatedTokens = try Self.generateGreedyAsyncEval(
                textDecoder: textDecoder,
                initialLogits: logits,
                cache: cache!,
                maxTokens: maxTokens,
                checkMLX: checkMLX,
                checkCancellation: checkCancellation
            )
        } else {
            generatedTokens = try Self.generateSlow(
                textDecoder: textDecoder,
                initialLogits: logits,
                cache: cache!,
                maxTokens: maxTokens,
                options: decodingOptions,
                hotwordCursor: tokenizer.flatMap { decodingOptions.hotwords?.makeCursor(tokenizer: $0) },
                checkMLX: checkMLX,
                checkCancellation: checkCancellation
            )
        }

        // Decode tokens to text
        if let tokenizer = tokenizer {
            let rawText = tokenizer.decode(tokens: generatedTokens.map { Int($0) })
            // Strip "language XX<asr_text>" prefix if present (auto-detection output)
            if let range = rawText.range(of: "<asr_text>") {
                return String(rawText[range.upperBound...]).trimmingCharacters(in: .whitespaces)
            }
            return rawText
        } else {
            // Fallback: return token IDs
            return generatedTokens.map { String($0) }.joined(separator: " ")
        }
    }

    /// Greedy with default options: temperature 0, no repetition penalty,
    /// no n-gram blocking or hotwords. The double-buffered asyncEval loop only kicks
    /// in for this configuration so we can guarantee bit-identical token
    /// sequences vs. the legacy `argMax(...).item()` decoder.
    static func isGreedyFastPath(_ options: Qwen3DecodingOptions) -> Bool {
        return options.repetitionPenalty == 1.0
            && options.noRepeatNgramSize == 0
            && options.temperature == 0.0
            && (options.hotwords?.phrases.isEmpty ?? true)
    }

    static func resolveBatchDecodingOptions(
        language: String?,
        maxTokens: Int?,
        context: String?,
        options: Qwen3DecodingOptions
    ) -> Qwen3DecodingOptions {
        var resolved = options
        if let language {
            resolved.language = language
        }
        if let maxTokens {
            resolved.maxTokens = maxTokens
        }
        if let context {
            resolved.context = context
        }
        return resolved
    }

    static func isExperimentalBatchedDecodeEnabled() -> Bool {
        ProcessInfo.processInfo.environment["QWEN3_ASR_EXPERIMENTAL_BATCH_DECODE"] == "1"
    }

    /// Return input indices grouped by encoder sequence length, bounded by
    /// `maxBatchSize`. Order within each bucket follows the input order so
    /// equal-length fixed chunks keep deterministic batching behaviour.
    static func makeSeqLenBatches(seqLens: [Int], maxBatchSize: Int) -> [[Int]] {
        guard !seqLens.isEmpty else { return [] }
        let cappedBatchSize = max(1, maxBatchSize)
        var bucketsBySeqLen: [Int: [[Int]]] = [:]
        var orderedSeqLens: [Int] = []

        for (index, seqLen) in seqLens.enumerated() {
            if bucketsBySeqLen[seqLen] == nil {
                bucketsBySeqLen[seqLen] = [[]]
                orderedSeqLens.append(seqLen)
            }
            var batches = bucketsBySeqLen[seqLen]!
            if batches[batches.count - 1].count >= cappedBatchSize {
                batches.append([])
            }
            batches[batches.count - 1].append(index)
            bucketsBySeqLen[seqLen] = batches
        }

        return orderedSeqLens.flatMap { bucketsBySeqLen[$0] ?? [] }
    }

    /// Double-buffered greedy decode loop. The key trick is to keep the
    /// "next token" as a lazy 0-D `MLXArray` (the result of `argMax`),
    /// build the *next* step's forward pass on top of it (still lazy),
    /// then call `MLX.asyncEval` so the GPU starts computing step N+1
    /// before we sync step N's int32 to CPU. The host-side EOS check
    /// and `generatedTokens.append` then overlap with the in-flight GPU
    /// work for step N+1 instead of stalling between every token.
    ///
    /// Greedy correctness invariant: argMax is deterministic, so this
    /// produces the exact same token sequence as the legacy loop on
    /// matching inputs.
    ///
    /// Cooperative cancellation: `checkCancellation` runs exactly once
    /// before each token's decoder work is submitted — here for token 0
    /// (the first `asyncEval` also forces the prefill), then inside the
    /// loop before every speculative N+1 graph. A throw abandons the
    /// in-flight step; nothing further is queued on the GPU.
    static func generateGreedyAsyncEval(
        textDecoder: QuantizedTextModel,
        initialLogits: MLXArray,
        cache initialCache: [(MLXArray, MLXArray)],
        maxTokens: Int,
        checkMLX: (() throws -> Void)? = nil,
        checkCancellation: () throws -> Void
    ) rethrows -> [Int32] {
        var generatedTokens: [Int32] = []
        guard maxTokens > 0 else { return generatedTokens }
        try checkCancellation()

        // Stage 0: argmax of the prefill's last logits. Stays lazy until
        // the first `.item()` below.
        //
        // Cast to int32 explicitly: MLX's `argmax` returns uint32, but the
        // legacy loop fed `embedTokens` an int32 tensor (built from a Swift
        // `Int32`). Quantized embedding lookup observably dispatches
        // differently on uint32 vs. int32, producing tokens that diverge
        // from the legacy path on a small fraction of inputs. Casting here
        // restores exact dtype parity, so greedy stays token-for-token
        // identical to the pre-optimisation decoder.
        var nextTokenArr = argMax(initialLogits, axis: -1).squeezed().asType(.int32)
        var cache = initialCache
        // Kick off the GPU on the first token (and the prefill cache that
        // step 1's graph will read from).
        asyncEval(nextTokenArr, cache)
        try checkMLX?()

        let eosToken = Int32(Qwen3ASRTokens.eosTokenId)

        for step in 0..<maxTokens {
            // Stage N+1's graph BEFORE syncing N. embedTokens expects a
            // [batch, seq] int32 tensor; nextTokenArr is 0-D so we expand
            // twice to [1, 1].
            //
            // Skip the speculative graph build on the LAST iteration —
            // we'd never consume it, and on tiny `maxTokens` the saved
            // GPU/host work matters.
            var nextTokenArrN1: MLXArray? = nil
            var cacheN1: [(MLXArray, MLXArray)]? = nil
            if step + 1 < maxTokens {
                try checkCancellation()
                let nextEmbed = textDecoder.embedTokens(
                    nextTokenArr.expandedDimensions(axis: 0).expandedDimensions(axis: 0)
                )
                let (hiddenN1, newCacheN1) = textDecoder(inputsEmbeds: nextEmbed, cache: cache)
                try checkMLX?()
                let lastHiddenN1 = hiddenN1[0..., (-1)..., .ellipsis]
                let logitsN1 = textDecoder.embedTokens.asLinear(lastHiddenN1)
                let argN1 = argMax(logitsN1, axis: -1).squeezed().asType(.int32)
                // Kick GPU on N+1 (chains after the asyncEval that is
                // still computing N).
                asyncEval(argN1, newCacheN1)
                nextTokenArrN1 = argN1
                cacheN1 = newCacheN1
            }

            // Now sync N. By the time we reach `.item()` the GPU has
            // very likely finished N already, and the cost of this call
            // shrinks to a host-side memcpy of one int32 — which itself
            // overlaps with the in-flight N+1 forward pass.
            try evaluateForRead(nextTokenArr, checkMLX: checkMLX)
            let nextToken = nextTokenArr.item(Int32.self)
            // Match the legacy loop semantics exactly: append the token
            // first, *then* break on EOS. The legacy loop emitted EOS
            // into `generatedTokens` whenever EOS was the most recent
            // pick, so greedy stays bit-identical.
            generatedTokens.append(nextToken)
            if nextToken == eosToken { break }

            guard let advancedCache = cacheN1, let advancedToken = nextTokenArrN1 else {
                // Final iteration without speculative work — nothing to
                // advance to; the loop will exit naturally next.
                break
            }
            cache = advancedCache
            nextTokenArr = advancedToken
        }
        return generatedTokens
    }

    // MARK: - Batched Greedy Decode
    //
    // Default path: serial per-row decoder forwards with one batched token
    // sync per step. This keeps row-level correctness identical to serial
    // transcribe while removing the naive B scalar `.item()` sync points.
    //
    // Experimental path (`QWEN3_ASR_EXPERIMENTAL_BATCH_DECODE=1`): true
    // [B,1,H] decoder forward with stacked KV cache, bucketed by encoder
    // sequence length. This is closer to vLLM/SGLang continuous batching but
    // remains gated until row-level correctness is resolved.

    func generateTextBatchedBulkSync(
        audioEmbedsBatch: [(embeds: MLXArray, seqLen: Int)],
        textDecoder: QuantizedTextModel,
        language: String?,
        maxTokens: Int,
        context: String? = nil
    ) -> [String] {
        let B = audioEmbedsBatch.count
        if B == 0 { return [] }
        if maxTokens <= 0 { return Self.decodeTokenBatch(allTokens: Array(repeating: [], count: B), tokenizer: tokenizer) }

        let (prefixTokenIds, suffixTokenIds) = Self.buildPromptTokenIds(
            language: language, context: context, tokenizer: tokenizer
        )
        let prefixLen = prefixTokenIds.count

        var itemCaches: [[(MLXArray, MLXArray)]] = []
        var currentItemTokenIds: [MLXArray] = []

        for pair in audioEmbedsBatch {
            let inputEmbeds = Self.buildInputEmbeds(
                audioEmbeds: pair.embeds,
                audioTokenCount: pair.seqLen,
                prefixTokenIds: prefixTokenIds,
                suffixTokenIds: suffixTokenIds,
                audioStartIndex: prefixLen,
                textDecoder: textDecoder
            )

            let (hiddenStates, itemCache) = textDecoder(inputsEmbeds: inputEmbeds)
            let seqLen = hiddenStates.dim(1)
            let lastHidden = hiddenStates[0..., (seqLen - 1)..<seqLen, 0...]
            let logits = textDecoder.embedTokens.asLinear(lastHidden)
            currentItemTokenIds.append(argMax(logits, axis: -1).asType(.int32))
            itemCaches.append(itemCache)
        }

        var currentBatchTokenIds = concatenated(currentItemTokenIds, axis: 0)  // [B, 1]
        asyncEval(currentBatchTokenIds)

        let eosToken = Int32(Qwen3ASRTokens.eosTokenId)
        var finished = [Bool](repeating: false, count: B)
        var allTokens: [[Int32]] = (0..<B).map { _ in [] }

        for step in 0..<maxTokens {
            var nextItemTokenIds: [MLXArray]?
            var nextItemCaches: [[(MLXArray, MLXArray)]]?
            var nextBatchTokenIds: MLXArray?

            if step + 1 < maxTokens {
                var stagedTokens: [MLXArray] = []
                var stagedCaches: [[(MLXArray, MLXArray)]] = []
                for b in 0..<B {
                    if finished[b] {
                        stagedTokens.append(currentItemTokenIds[b])
                        stagedCaches.append(itemCaches[b])
                        continue
                    }

                    let tokenEmbeds = textDecoder.embedTokens(currentItemTokenIds[b])
                    let (hiddenStates, newCache) = textDecoder(inputsEmbeds: tokenEmbeds, cache: itemCaches[b])
                    let lastHidden = hiddenStates[0..., (-1)..., .ellipsis]
                    let logits = textDecoder.embedTokens.asLinear(lastHidden)
                    stagedTokens.append(argMax(logits, axis: -1).asType(.int32))
                    stagedCaches.append(newCache)
                }

                let stagedBatch = concatenated(stagedTokens, axis: 0)
                asyncEval(stagedBatch)
                nextItemTokenIds = stagedTokens
                nextItemCaches = stagedCaches
                nextBatchTokenIds = stagedBatch
            }

            // One CPU synchronization per decode step for the whole batch,
            // rather than B scalar `.item()` calls. Decoder forwards remain
            // per-item, so this path preserves serial row correctness while
            // removing the dominant host sync pattern from naive batching.
            let tokenValues = currentBatchTokenIds.reshaped([B]).asArray(Int32.self)
            for b in 0..<B {
                if finished[b] { continue }
                let t = tokenValues[b]
                allTokens[b].append(t)
                if t == eosToken { finished[b] = true }
            }

            if finished.allSatisfy({ $0 }) { break }
            guard let nextItemTokenIds, let nextItemCaches, let nextBatchTokenIds else { break }
            currentItemTokenIds = nextItemTokenIds
            itemCaches = nextItemCaches
            currentBatchTokenIds = nextBatchTokenIds
        }

        return Self.decodeTokenBatch(allTokens: allTokens, tokenizer: tokenizer)
    }

    func generateTextBatched(
        audioEmbedsBatch: [(embeds: MLXArray, seqLen: Int)],
        textDecoder: QuantizedTextModel,
        language: String?,
        maxTokens: Int,
        context: String? = nil
    ) -> [String] {
        let B = audioEmbedsBatch.count
        if B == 0 { return [] }
        if maxTokens <= 0 { return Self.decodeTokenBatch(allTokens: Array(repeating: [], count: B), tokenizer: tokenizer) }

        precondition(
            audioEmbedsBatch.allSatisfy { $0.seqLen == audioEmbedsBatch[0].seqLen },
            "generateTextBatched currently requires equal-length audio encoder outputs"
        )

        let eosToken = Int32(Qwen3ASRTokens.eosTokenId)

        // Phase 1: Build prompt token IDs for each item.
        // All items share the same prefix tokens; only the audio_pad count differs.
        let (prefixTokenIds, suffixTokenIds) = Self.buildPromptTokenIds(
            language: language, context: context, tokenizer: tokenizer
        )
        let prefixLen = prefixTokenIds.count

        var perItemInputEmbeds: [MLXArray] = []

        for pair in audioEmbedsBatch {
            let inputEmbeds = Self.buildInputEmbeds(
                audioEmbeds: pair.embeds,
                audioTokenCount: pair.seqLen,
                prefixTokenIds: prefixTokenIds,
                suffixTokenIds: suffixTokenIds,
                audioStartIndex: prefixLen,
                textDecoder: textDecoder
            )
            perItemInputEmbeds.append(inputEmbeds.squeezed(axis: 0))
        }

        // Phase 2: Prefill each chunk independently, then stack the KV cache
        // into one batched cache. This preserves the exact single-item prefill
        // semantics while still letting the autoregressive decode loop run as
        // one [B, 1, H] stream. Batched prefill can be revisited once it has a
        // bit-exact regression test against the serial path.
        var itemCaches: [[(MLXArray, MLXArray)]] = []
        var itemFirstTokenIds: [MLXArray] = []
        for inputEmbeds in perItemInputEmbeds {
            let itemInput = inputEmbeds.expandedDimensions(axis: 0)
            let (hiddenStates, itemCache) = textDecoder(inputsEmbeds: itemInput)
            let seqLen = hiddenStates.dim(1)
            let lastHidden = hiddenStates[0..., (seqLen - 1)..<seqLen, 0...]
            let logits = textDecoder.embedTokens.asLinear(lastHidden)
            itemFirstTokenIds.append(argMax(logits, axis: -1).asType(.int32))
            itemCaches.append(itemCache)
        }

        let batchTokenIds = concatenated(itemFirstTokenIds, axis: 0)  // [B, 1]
        var batchCache: [(MLXArray, MLXArray)] = []
        for layerIndex in 0..<itemCaches[0].count {
            let keys = concatenated(itemCaches.map { $0[layerIndex].0 }, axis: 0)
            let values = concatenated(itemCaches.map { $0[layerIndex].1 }, axis: 0)
            batchCache.append((keys, values))
        }

        var finished = [Bool](repeating: false, count: B)
        var allTokens: [[Int32]] = (0..<B).map { _ in [] }

        // Phase 4: Batched autoregressive decode.
        //
        // Strategy (inspired by vLLM/SGLang continuous batching, simplified):
        //
        // We keep the batched KV cache as a single tensor [B, numKVHeads, T, headDim]
        // and grow it uniformly for ALL items—including finished ones that contribute
        // pad tokens. This avoids the PagedAttention complexity (variable cache lengths
        // per item) at the cost of a small amount of wasted compute on pad tokens for
        // items that already hit EOS. For ASR with equal-length audio chunks, this
        // waste is near-zero because all items finish within a few tokens of each other.
        //
        // The key win: each decode step does ONE batched [B,1,H] forward pass through
        // all 28 decoder layers. The quantized weight dequant + GEMM (the bottleneck)
        // is amortised across B items instead of being repeated B times.

        var batchKVCache = batchCache  // [(MLXArray, MLXArray)], each [B, numKVHeads, T, headDim]
        var currentTokenIds = batchTokenIds  // [B, 1]
        asyncEval(currentTokenIds, batchKVCache)

        for step in 0..<maxTokens {
            var nextTokenIdsN1: MLXArray?
            var cacheN1: [(MLXArray, MLXArray)]?

            if step + 1 < maxTokens {
                // Embed all B tokens (finished items get re-embedded; their
                // logits are ignored). Cache grows uniformly.
                let batchEmbeds = textDecoder.embedTokens(currentTokenIds)  // [B, 1, H]

                // Single batched forward for ALL items.
                let (hidden, newBatchCache) = textDecoder(inputsEmbeds: batchEmbeds, cache: batchKVCache)

                // Batched LM head on the last position.
                let lastH = hidden[0..., (-1)..., 0...]  // [B, 1, H]
                var perItemTokenIds: [MLXArray] = []
                for b in 0..<B {
                    let itemHidden = lastH[b..<(b + 1), 0..., 0...]  // [1, 1, H]
                    let itemLogits = textDecoder.embedTokens.asLinear(itemHidden)  // [1, 1, V]
                    perItemTokenIds.append(argMax(itemLogits, axis: -1).asType(.int32))
                }
                let nextBatchTokenIds = concatenated(perItemTokenIds, axis: 0)  // [B, 1]

                asyncEval(nextBatchTokenIds, newBatchCache)
                nextTokenIdsN1 = nextBatchTokenIds
                cacheN1 = newBatchCache
            }

            // Sync the whole [B, 1] token tensor once. This avoids B separate
            // scalar host/device sync points and keeps row extraction aligned
            // with MLX's contiguous flattened layout.
            let tokenValues = currentTokenIds.reshaped([B]).asArray(Int32.self)
            for b in 0..<B {
                if finished[b] { continue }
                let t = tokenValues[b]
                allTokens[b].append(t)
                if t == eosToken { finished[b] = true }
            }

            if finished.allSatisfy({ $0 }) { break }

            guard let nextTokenIdsN1, let cacheN1 else { break }
            currentTokenIds = nextTokenIdsN1
            batchKVCache = cacheN1
        }

        return Self.decodeTokenBatch(allTokens: allTokens, tokenizer: tokenizer)
    }

    /// Build the shared prompt prefix token IDs and per-item suffix.
    /// The prefix is everything up to (not including) the audio_pad tokens.
    /// The suffix is everything after them.
    static func buildPromptTokenIds(
        language: String?,
        context: String?,
        tokenizer: Qwen3Tokenizer?
    ) -> (prefix: [Int32], suffix: [Int32]) {
        let T = Qwen3ASRTokens.self

        // Prefix: everything before the audio_pad tokens.
        var prefix: [Int32] = []
        prefix.append(contentsOf: [T.imStartTokenId, T.systemTokenId, T.newlineTokenId].map { Int32($0) })
        if let context = context, !context.isEmpty, let tokenizer = tokenizer {
            let contextTokens = tokenizer.encode(context)
            prefix.append(contentsOf: contextTokens.map { Int32($0) })
        }
        prefix.append(contentsOf: [T.imEndTokenId, T.newlineTokenId].map { Int32($0) })
        prefix.append(contentsOf: [T.imStartTokenId, T.userTokenId, T.newlineTokenId, T.audioStartTokenId].map { Int32($0) })

        // Suffix: everything after the audio_pad tokens.
        var suffix: [Int32] = []
        suffix.append(contentsOf: [T.audioEndTokenId, T.imEndTokenId, T.newlineTokenId].map { Int32($0) })
        suffix.append(contentsOf: [T.imStartTokenId, T.assistantTokenId, T.newlineTokenId].map { Int32($0) })
        if let lang = language, let tokenizer = tokenizer {
            let langPrefix = "language \(lang)"
            let langTokens = tokenizer.encode(langPrefix)
            suffix.append(contentsOf: langTokens.map { Int32($0) })
        }
        suffix.append(Int32(T.asrTextTokenId))

        return (prefix, suffix)
    }

    static func buildInputEmbeds(
        audioEmbeds: MLXArray,
        audioTokenCount: Int,
        prefixTokenIds: [Int32],
        suffixTokenIds: [Int32],
        audioStartIndex: Int,
        textDecoder: QuantizedTextModel
    ) -> MLXArray {
        var inputIds = prefixTokenIds
        for _ in 0..<audioTokenCount {
            inputIds.append(Int32(Qwen3ASRTokens.audioTokenId))
        }
        inputIds.append(contentsOf: suffixTokenIds)

        let inputIdsTensor = MLXArray(inputIds).expandedDimensions(axis: 0)
        var inputEmbeds = textDecoder.embedTokens(inputIdsTensor)

        let audioEmbedsTyped = audioEmbeds.asType(inputEmbeds.dtype)
        let audioEndIndex = audioStartIndex + audioTokenCount
        let beforeAudio = inputEmbeds[0..., 0..<audioStartIndex, 0...]
        let afterAudio = inputEmbeds[0..., audioEndIndex..., 0...]
        inputEmbeds = concatenated([beforeAudio, audioEmbedsTyped, afterAudio], axis: 1)
        return inputEmbeds
    }

    static func decodeTokenBatch(
        allTokens: [[Int32]],
        tokenizer: Qwen3Tokenizer?
    ) -> [String] {
        guard let tokenizer = tokenizer else {
            return allTokens.map { $0.map { String($0) }.joined(separator: " ") }
        }
        return allTokens.map { tokens in
            let rawText = tokenizer.decode(tokens: tokens.map { Int($0) })
            if let range = rawText.range(of: "<asr_text>") {
                return String(rawText[range.upperBound...]).trimmingCharacters(in: .whitespaces)
            }
            return rawText
        }
    }

    /// Legacy decode loop kept verbatim for the non-greedy slow path.
    /// `pickNextToken` here pulls logits to CPU for repetition penalty,
    /// n-gram masking, and temperature sampling, so there's no benefit
    /// from `asyncEval` overlap.
    static func generateSlow(
        textDecoder: QuantizedTextModel,
        initialLogits: MLXArray,
        cache initialCache: [(MLXArray, MLXArray)],
        maxTokens: Int,
        options: Qwen3DecodingOptions,
        hotwordCursor: HotwordTrie.Cursor? = nil,
        checkMLX: (() throws -> Void)? = nil,
        checkCancellation: () throws -> Void
    ) rethrows -> [Int32] {
        var generatedTokens: [Int32] = []
        guard maxTokens > 0 else { return generatedTokens }
        var cache: [(MLXArray, MLXArray)]? = initialCache
        var cursor = hotwordCursor

        // Cooperative cancellation: one checkpoint before each token's
        // decoder work — here for token 0 (this pick forces the prefill),
        // then per loop iteration after the EOS exit so natural termination
        // never runs an extra checkpoint.
        try checkCancellation()
        var nextToken = try Self.pickNextToken(
            logits: initialLogits,
            generatedSoFar: generatedTokens,
            options: options,
            hotwordCursor: cursor,
            checkMLX: checkMLX
        )
        generatedTokens.append(nextToken)

        for _ in 1..<maxTokens {
            if nextToken == Int32(Qwen3ASRTokens.eosTokenId) { break }
            try checkCancellation()

            let tokenEmbeds = textDecoder.embedTokens(
                MLXArray([nextToken]).expandedDimensions(axis: 0)
            )
            let (hiddenStates, newCache) = textDecoder(inputsEmbeds: tokenEmbeds, cache: cache)
            try checkMLX?()
            cache = newCache

            let lastHiddenNext = hiddenStates[0..., (-1)..., .ellipsis]
            let logits = textDecoder.embedTokens.asLinear(lastHiddenNext)
            cursor?.advance(token: Int(nextToken))
            nextToken = try Self.pickNextToken(
                logits: logits,
                generatedSoFar: generatedTokens,
                options: options,
                hotwordCursor: cursor,
                checkMLX: checkMLX
            )
            generatedTokens.append(nextToken)
        }
        return generatedTokens
    }

    // MARK: - Decoder knobs

    /// MLX's item and asArray methods evaluate a lazy tensor and then read
    /// its storage. Check for failures before touching that storage. Callers
    /// without a scoped handler keep their original evaluation path.
    private static func evaluateForRead(
        _ array: MLXArray, checkMLX: (() throws -> Void)?
    ) rethrows {
        guard checkMLX != nil else { return }
        try checkMLX?()
        array.eval()
        try checkMLX?()
    }

    /// Pick the next token from a logits tensor, applying repetition
    /// penalty, phrase bias, no-repeat n-gram masking, and optional temperature sampling.
    ///
    /// With default options (repetition=1.0, noRepeat=0, temperature=0) the
    /// result is the same `argMax` the decoder used pre-refactor.
    /// Implementation pulls logits to CPU (a 1-D Float array of vocab size)
    /// so we can manipulate entries in-place without fighting MLX indexing.
    ///
    /// Access is `internal static` (not `private`) so
    /// ``Qwen3DecodingOptionsTests`` can exercise the sampler directly via
    /// ``@testable import Qwen3ASR`` — there is no GPU or model download
    /// involved so the path is trivially unit-testable once reachable.
    static func pickNextToken(
        logits: MLXArray,
        generatedSoFar: [Int32],
        options: Qwen3DecodingOptions,
        hotwordCursor: HotwordTrie.Cursor? = nil,
        checkMLX: (() throws -> Void)? = nil
    ) rethrows -> Int32 {
        try checkMLX?()
        // Fast path — pure greedy, no modifications.
        if hotwordCursor == nil && isGreedyFastPath(options) {
            return argMax(logits, axis: -1).squeezed().item(Int32.self)
        }

        // Pull logits to CPU. `logits` is [1, 1, vocabSize]; after squeeze
        // and conversion we have a plain `[Float]` of length vocabSize.
        let flat = logits.squeezed().asType(.float32)
        try evaluateForRead(flat, checkMLX: checkMLX)
        let vocabSize = flat.size
        var scores: [Float] = flat.asArray(Float.self)
        precondition(scores.count == vocabSize, "pickNextToken: vocab size mismatch")

        // Repetition penalty: divide logits for already-generated tokens.
        if options.repetitionPenalty > 1.0 && !generatedSoFar.isEmpty {
            let penalty = options.repetitionPenalty
            for token in Set(generatedSoFar) {
                let idx = Int(token)
                guard idx >= 0, idx < vocabSize else { continue }
                let v = scores[idx]
                // Positive logits divide; negative logits multiply — matches
                // HuggingFace's implementation so the penalty always reduces
                // the probability of the repeated token.
                scores[idx] = v > 0 ? v / penalty : v * penalty
            }
        }

        // Apply each phrase bonus before masking so a banned token stays banned.
        hotwordCursor?.apply(to: &scores)

        // No-repeat-ngram: any next token whose emission would form a
        // repeated n-gram of size N gets pushed to -infinity.
        let n = options.noRepeatNgramSize
        if n > 0 && generatedSoFar.count >= n - 1 {
            let lastPrefix = Array(generatedSoFar.suffix(n - 1))
            // Walk every position where `lastPrefix` already appeared —
            // the token that followed it becomes forbidden as the NEXT
            // token now.
            if generatedSoFar.count >= n {
                for i in 0...(generatedSoFar.count - n) {
                    let window = Array(generatedSoFar[i..<(i + n - 1)])
                    guard window == lastPrefix else { continue }
                    let forbidden = Int(generatedSoFar[i + n - 1])
                    if forbidden >= 0 && forbidden < vocabSize {
                        scores[forbidden] = -.infinity
                    }
                }
            }
        }

        // Temperature sampling via Gumbel-max trick:
        // argmax(logits/T + Gumbel(0,1)) ~ categorical(softmax(logits/T)).
        if options.temperature > 0 {
            let t = options.temperature
            for i in 0..<vocabSize {
                let u = Float.random(in: 1e-6...1.0)
                scores[i] = scores[i] / t - Float.log(-Float.log(u))
            }
        }

        // Argmax of the adjusted scores.
        var bestIdx = 0
        var bestScore = -Float.infinity
        for i in 0..<vocabSize where scores[i] > bestScore {
            bestScore = scores[i]
            bestIdx = i
        }
        return Int32(bestIdx)
    }
}

// MARK: - Backward Compatibility (delegates to HuggingFaceDownloader)

public extension Qwen3ASRModel {
    static func sanitizedCacheKey(for modelId: String) -> String {
        HuggingFaceDownloader.sanitizedCacheKey(for: modelId)
    }

    static func validatedRemoteFileName(_ file: String) throws -> String {
        try HuggingFaceDownloader.validatedRemoteFileName(file)
    }

    static func validatedLocalPath(directory: URL, fileName: String) throws -> URL {
        try HuggingFaceDownloader.validatedLocalPath(directory: directory, fileName: fileName)
    }
}

// MARK: - Model Size Detection

/// Supported ASR model sizes
public enum ASRModelSize {
    case small  // 0.6B
    case large  // 1.7B

    /// Default model IDs on HuggingFace
    public var defaultModelId: String {
        switch self {
        case .small: return "aufklarer/Qwen3-ASR-0.6B-MLX-4bit"
        case .large: return "aufklarer/Qwen3-ASR-1.7B-MLX-8bit"
        }
    }

    /// Audio encoder config for this model size
    public var audioConfig: Qwen3AudioEncoderConfig {
        switch self {
        case .small: return .small
        case .large: return .large
        }
    }

    /// Text decoder config for this model size and quantization bits
    public func textConfig(bits: Int) -> TextDecoderConfig {
        switch (self, bits) {
        case (.small, 8): return .small8bit
        case (.small, 5): return .small5bit
        case (.small, _): return .small
        case (.large, 8): return .large8bit
        case (.large, 5): return .large5bit
        case (.large, _): return .large
        }
    }

    /// Text decoder config for this model size (default bits)
    public var textConfig: TextDecoderConfig {
        switch self {
        case .small: return .small
        case .large: return .large
        }
    }

    /// Detect model size from a HuggingFace model ID
    public static func detect(from modelId: String) -> ASRModelSize {
        let lower = modelId.lowercased()
        if lower.contains("1.7b") || lower.contains("fourier-2b") {
            return .large
        }
        return .small
    }

    /// Detect quantization bits from a HuggingFace model ID.
    /// Returns 4 by default for 0.6B, 8 for 1.7B if not specified.
    public static func detectBits(from modelId: String) -> Int {
        let lower = modelId.lowercased()
        if lower.contains("8bit") || lower.contains("8-bit") {
            return 8
        }
        if lower.contains("5bit") || lower.contains("5-bit") {
            return 5
        }
        if lower.contains("4bit") || lower.contains("4-bit") {
            return 4
        }
        // Default: 4 for small, 8 for large (backwards-compatible)
        let size = detect(from: modelId)
        return size == .large ? 8 : 4
    }
}

// MARK: - Memory guards (Bug 4b/4f support)

internal enum Qwen3ASRMemory {
    #if os(iOS)
    static let runningOnIOS = true
    #else
    static let runningOnIOS = false
    #endif

    // The device-wide Metal working set is not an iOS app memory budget.
    // Leave the caller's wired limit alone, including any explicit override.
    static func configureWiredMemory(
        isIOS: Bool = runningOnIOS, pin: () -> Void = { MetalBudget.pinMemory() }
    ) {
        if !isIOS { pin() }
    }

    /// Threshold below which the 1.7B variant triggers a load-time RAM
    /// warning. Total physical memory is the pragmatic signal — observed
    /// hangs cluster on 8/16 GB Macs with other apps open; 24 GB+ has
    /// consistently completed inference in our benchmarks. Exposed
    /// `internal` so unit tests can pin the threshold.
    static let largeModelRAMWarningThresholdGB: Double = 24.0

    /// MLX cache ceiling applied when loading the 1.7B variant. mlx-swift's
    /// default tracks `recommendedMaxWorkingSetSize` which on a 16 GB Mac
    /// can grow to several GB under sustained decoding — pushing residency
    /// past unified-memory headroom and triggering swap. We bound the
    /// scratch pool to `min(4 GB, 25% of physical RAM)`: well above the
    /// per-token decoder working set, but small enough to leave room for
    /// the OS and other apps.
    static func cacheLimitForLarge(physicalMemoryBytes: Int) -> Int {
        let fourGB = 4 * 1024 * 1024 * 1024
        let quarterRAM = physicalMemoryBytes / 4
        return max(0, min(fourGB, quarterRAM))
    }

    /// The 0.6B variant needs a smaller scratch pool than 1.7B. Bound it
    /// to `min(1 GB, 12.5% of physical RAM)` for repeated transcription.
    static func cacheLimitForSmall(physicalMemoryBytes: Int) -> Int {
        let oneGB = 1 * 1024 * 1024 * 1024
        let eighthRAM = physicalMemoryBytes / 8
        return max(0, min(oneGB, eighthRAM))
    }

    /// True when the 1.7B variant should print the soft RAM warning. Total
    /// (not available) RAM is the pragmatic signal — see threshold doc.
    static func shouldWarnForLarge(physicalMemoryBytes: UInt64) -> Bool {
        let physicalGB = Double(physicalMemoryBytes) / 1_073_741_824.0
        return physicalGB < largeModelRAMWarningThresholdGB
    }

    /// Emit a human-readable RAM-pressure warning to stderr (NDJSON-IPC safe).
    /// Naming the alternative model IDs so the user can copy-paste.
    static func emitLargeRAMWarning(physicalMemoryBytes: UInt64) {
        let physicalGB = Double(physicalMemoryBytes) / 1_073_741_824.0
        let msg = """
            [Qwen3ASR] Warning: loading 1.7B variant on \(String(format: "%.0f", physicalGB)) GB Mac.
            [Qwen3ASR]   The 1.7B model has been observed to swap and stall on <\(Int(largeModelRAMWarningThresholdGB)) GB systems
            [Qwen3ASR]   when other apps are running. If you see a hang, consider:
            [Qwen3ASR]     aufklarer/Qwen3-ASR-0.6B-MLX-8bit   (recommended for 8-16 GB)
            [Qwen3ASR]     aufklarer/Qwen3-ASR-1.7B-MLX-4bit   (smaller, similar quality)
            """
        FileHandle.standardError.write(Data((msg + "\n").utf8))
    }

    /// Format memory readings (active / cache / peak in bytes) for
    /// human-readable logging. Centralized so the formatting is consistent
    /// across load-time + transcribe-time telemetry. Sizes are reported in
    /// MB. This overload takes `Int` directly so unit tests don't depend on
    /// `MLX.Memory.Snapshot`'s sealed initializer.
    static func formatSnapshot(active: Int, cache: Int, peak: Int, label: String) -> String {
        let mb: (Int) -> String = { String(format: "%.0f MB", Double($0) / 1_048_576.0) }
        return "[Qwen3ASR][mem] \(label): "
            + "active=\(mb(active)) "
            + "cache=\(mb(cache)) "
            + "peak=\(mb(peak))"
    }

    /// Production-callsite overload that adapts a live `MLX.Memory.Snapshot`.
    static func formatSnapshot(_ s: MLX.Memory.Snapshot, label: String) -> String {
        formatSnapshot(
            active: s.activeMemory, cache: s.cacheMemory, peak: s.peakMemory,
            label: label)
    }
}

// MARK: - Model Loading

public extension Qwen3ASRModel {
    /// Load model from HuggingFace hub with automatic weight downloading.
    static func fromPretrained(
        modelId: String = "aufklarer/Qwen3-ASR-0.6B-MLX-4bit",
        cacheDir: URL? = nil,
        offlineMode: Bool = false,
        downloadOptions: DownloadOptions = .init(),
        progressHandler: ((Double, String) -> Void)? = nil
    ) async throws -> Qwen3ASRModel {
        try await fromPretrained(
            modelId: modelId, subfolder: nil, cacheDir: cacheDir, offlineMode: offlineMode,
            downloadOptions: downloadOptions, progressHandler: progressHandler)
    }

    /// Load an MLX bundle from a Hugging Face repository subfolder.
    ///
    /// `cacheDir` is the repository cache root. The selected folder supplies
    /// the configuration, weights, and tokenizer. The root `config.json` is
    /// fetched when available for Hub attribution and is optional offline.
    static func fromPretrained(
        modelId: String = "aufklarer/Qwen3-ASR-0.6B-MLX-4bit",
        subfolder: String?,
        cacheDir: URL? = nil,
        offlineMode: Bool = false,
        downloadOptions: DownloadOptions = .init(),
        progressHandler: ((Double, String) -> Void)? = nil
    ) async throws -> Qwen3ASRModel {
        progressHandler?(0.0, "Downloading model...")

        let estimatedSize = ASRModelSize.detect(from: modelId)

        // Bug 4b: soft RAM warning for the 1.7B variant. Emit BEFORE the
        // download so users see it on the first byte, not after a 1.7 GB
        // transfer. Routed to stderr to keep stdout clean for NDJSON-IPC
        // consumers (speech-studio sidecar).
        if estimatedSize == .large {
            let physical = ProcessInfo.processInfo.physicalMemory
            if Qwen3ASRMemory.shouldWarnForLarge(physicalMemoryBytes: physical) {
                Qwen3ASRMemory.emitLargeRAMWarning(physicalMemoryBytes: physical)
            }
        }

        // Bug 4f: pre-load memory snapshot for telemetry. Cheap to call;
        // gives us a baseline to compare against the post-load snapshot.
        let memBeforeLoad = MLX.Memory.snapshot()

        // Get cache directory
        let cacheDir = try cacheDir ?? HuggingFaceDownloader.getCacheDirectory(for: modelId)

        let modelDir: URL
        let modelSize: ASRModelSize
        let bits: Int
        let bundleWeights: [URL]?
        let handleDownloadProgress: (Double) -> Void = { progress in
            progressHandler?(progress * 0.8, "Downloading weights...")
        }

        // Download weights and tokenizer files (skips files that already exist on disk)
        // Download is the slowest part — give it 0-80% of progress
        if let subfolder {
            modelDir = try HuggingFaceDownloader.validatedLocalPath(directory: cacheDir, relativePath: subfolder)
            bundleWeights = try await HuggingFaceDownloader.downloadWeights(
                modelId: modelId,
                to: cacheDir,
                subfolder: subfolder,
                requiredFiles: ["config.json", "vocab.json"],
                additionalFiles: ["merges.txt", "tokenizer_config.json"],
                offlineMode: offlineMode,
                downloadOptions: downloadOptions,
                progressHandler: handleDownloadProgress
            )
            let config = try MLXBundleConfiguration(contentsOf: modelDir.appendingPathComponent("config.json"))
            modelSize = config.size
            bits = config.bits
        } else {
            modelDir = cacheDir
            modelSize = estimatedSize
            bits = ASRModelSize.detectBits(from: modelId)
            bundleWeights = nil
            try await HuggingFaceDownloader.downloadWeights(
                modelId: modelId,
                to: cacheDir,
                additionalFiles: ["vocab.json", "merges.txt", "tokenizer_config.json"],
                offlineMode: offlineMode,
                downloadOptions: downloadOptions,
                progressHandler: handleDownloadProgress
            )
        }

        progressHandler?(0.80, "Loading tokenizer...")

        // Create model with appropriate config for detected size and bits
        let model = withThrowawayRandomState {
            Qwen3ASRModel(
                audioConfig: modelSize.audioConfig,
                textConfig: modelSize.textConfig(bits: bits)
            )
        }

        // Load tokenizer from vocab.json
        let vocabPath = modelDir.appendingPathComponent("vocab.json")
        if FileManager.default.fileExists(atPath: vocabPath.path) {
            let tokenizer = Qwen3Tokenizer()
            try tokenizer.load(from: vocabPath)
            model.setTokenizer(tokenizer)
        }

        progressHandler?(0.85, "Loading audio encoder weights...")

        // Load audio encoder weights
        let weightFiles = try bundleWeights ?? WeightLoader.safetensorFiles(in: modelDir)
        try WeightLoader.loadWeights(into: model.audioEncoder, from: weightFiles)

        progressHandler?(0.92, "Loading text decoder weights...")

        // Initialize and load text decoder
        model.initializeTextDecoder()
        if let textDecoder = model.textDecoder {
            try WeightLoader.loadTextDecoderWeights(into: textDecoder, from: weightFiles)
        }

        Qwen3ASRMemory.configureWiredMemory()

        // Register both variants in the process-wide budget. The shared
        // coordinator preserves the tightest live ceiling and the caller's
        // budget, including when models unload in a different order.
        let physical = Int(ProcessInfo.processInfo.physicalMemory)
        let cacheCeiling = modelSize == .large
            ? Qwen3ASRMemory.cacheLimitForLarge(physicalMemoryBytes: physical)
            : Qwen3ASRMemory.cacheLimitForSmall(physicalMemoryBytes: physical)
        model.mlxCacheLimitLease = Qwen3ASRCacheLimitCoordinator.shared.acquire(
            ceiling: cacheCeiling)

        // Bug 4f: post-load memory snapshot. Difference vs `memBeforeLoad`
        // is the model's load-time footprint (weights + activations +
        // metallib JIT). Useful for tuning the cache cap and for spotting
        // load-time regressions in PRs.
        let memAfterLoad = MLX.Memory.snapshot()
        AudioLog.modelLoading.info("\(Qwen3ASRMemory.formatSnapshot(memBeforeLoad, label: "pre-load"))")
        AudioLog.modelLoading.info("\(Qwen3ASRMemory.formatSnapshot(memAfterLoad, label: "post-load"))")
        // Display max(0, delta): MLX can free cached weights between
        // snapshots, which makes "active" go down; clamp at 0 so the
        // load-delta label stays meaningful in logs.
        let loadActiveDelta = max(0, memAfterLoad.activeMemory - memBeforeLoad.activeMemory)
        AudioLog.modelLoading.info(
            "[Qwen3ASR][mem] load delta (active): \(String(format: "%.0f MB", Double(loadActiveDelta) / 1_048_576.0))")

        progressHandler?(1.0, "Ready")

        return model
    }
}
