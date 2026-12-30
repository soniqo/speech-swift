import Foundation
import MLX
import MLXNN
import PersonaPlex   // sampleTextWithPenalty, sampleTopKWithPenalty
import AudioCommon

// MARK: - Streaming config

public struct HibikiStreamingConfig: Sendable {
    /// Frames accumulated before the first chunk is emitted.
    public var firstChunkFrames: Int
    /// Frames per subsequent chunk.
    public var chunkFrames: Int

    public init(firstChunkFrames: Int = 25, chunkFrames: Int = 25) {
        self.firstChunkFrames = firstChunkFrames
        self.chunkFrames = chunkFrames
    }

    public static let `default` = HibikiStreamingConfig()
}

// MARK: - Driver

/// At 12.5 Hz, short utterances can end before the first translated word.
/// Give the codec up to 32 source frames (2.56 s) the full silence context.
/// Longer recordings keep their existing frame schedule and memory budget.
struct HibikiInputPlan {
    let sourceFrames: Int
    let warmup: Int
    let encodedFrames: Int
    let maxSteps: Int

    init(frames: Int, maxDelay: Int) {
        sourceFrames = frames
        warmup = frames <= 32 ? maxDelay : 0
        let limit = max(frames * 5 / 2, frames + 20)
        encodedFrames = warmup == 0 ? frames : limit
        maxSteps = warmup + limit
    }

    /// The cache starts filled with the audio start/end token. Leave that
    /// token at the first frame after speech, then feed encoded silence.
    func fill(_ stream: inout [Int32], delay: Int, channel: Int, primer: [Int32], codes: [Int32]) {
        for t in 0..<warmup {
            stream[t + delay] = primer[channel * warmup + t]
        }
        for t in 0..<encodedFrames where t != sourceFrames {
            stream[warmup + t + delay] = codes[channel * encodedFrames + t]
        }
    }
}

public extension HibikiTranslateModel {

    /// Translate source-language speech to English speech (offline).
    ///
    /// Output length is **variable**, driven by sampled EOS: Hibiki emits
    /// text-PAD while it accumulates source context, then content text +
    /// audio, then text-EOS. Output runs ~1.5× the source duration on
    /// FLEURS-style inputs, capped at `max(tSrc * 5/2, tSrc + 20)` steps
    /// (~2.5× source) as a safety bound. Callers should not assume
    /// `output_duration == input_duration`.
    ///
    /// - Parameters:
    ///   - sourceAudio: PCM samples at 24 kHz, mono.
    ///   - sourceLanguage: hint only — Hibiki Zero auto-detects.
    ///   - verbose: print per-phase timings.
    /// - Returns: tuple of (English audio samples at 24 kHz, generated text token IDs).
    func translate(
        sourceAudio: [Float],
        sourceLanguage: HibikiSourceLanguage = .fr,
        verbose: Bool = false
    ) -> (audio: [Float], textTokens: [Int32]) {
        let totalStart = CFAbsoluteTimeGetCurrent()
        let nQ = cfg.temporal.nQ                                     // 16
        let numStreams = cfg.numStreams                              // 33
        let delays = cfg.delays                                      // 33 entries
        let maxDelay = cfg.maxDelay                                  // 2

        // 1. Encode source audio with Mimi.
        let encStart = CFAbsoluteTimeGetCurrent()
        guard !sourceAudio.isEmpty else { return ([], []) }
        let hop = Int((mimi.sampleRate / mimi.frameRate).rounded())
        var plan = HibikiInputPlan(frames: (sourceAudio.count + hop - 1) / hop, maxDelay: maxDelay)
        var primer: [Int32] = []
        var pcm = sourceAudio
        if plan.warmup > 0 {
            // Encode the primer independently to preserve Mimi's causal padding
            // at the start of the actual recording.
            primer = mimi.encode(MLXArray.zeros([1, 1, plan.warmup * hop])).asArray(Int32.self)
            pcm += [Float](repeating: 0, count: plan.encodedFrames * hop - pcm.count)
        }
        let sourceCodes = mimi.encode(MLXArray(pcm).reshaped([1, 1, pcm.count]))
        eval(sourceCodes)
        if plan.warmup == 0 {
            plan = HibikiInputPlan(frames: sourceCodes.shape[2], maxDelay: 0)
        }
        guard plan.sourceFrames > 0, sourceCodes.shape == [1, nQ, plan.encodedFrames],
              primer.count == nQ * plan.warmup else { return ([], []) }
        let tSrc = plan.sourceFrames + plan.warmup
        if verbose {
            print("  Mimi encode: \(String(format: "%.2f", CFAbsoluteTimeGetCurrent() - encStart))s, frames: \(tSrc)")
        }

        // 2. Initialize 33-stream token cache.
        //
        // Critical: pre-fill with **initial tokens** (the LAST index in each
        // embedding table — `textCard` for text, `card` for audio), NOT -1.
        // Upstream Moshi's `_step` reads `state.initial[k]` for any position
        // within the codebook's delay warm-up window. Those initial tokens
        // have trained embeddings; using -1 (masked to zero) leaves the model
        // running effectively unconditional during warm-up and badly
        // misaligned for the rest of the sequence. (The previous bug here
        // produced English subwords unrelated to the source content.)
        let maxSteps = plan.maxSteps
        let totalLen = maxSteps + maxDelay + 2
        let textInit = Int32(cfg.temporal.textInitialTokenId)        // = textCard
        let audioInit = Int32(cfg.temporal.initialTokenId)           // = card
        var tokenCache: [[Int32]] = []
        tokenCache.reserveCapacity(numStreams)
        tokenCache.append([Int32](repeating: textInit, count: totalLen))
        for _ in 1..<numStreams {
            tokenCache.append([Int32](repeating: audioInit, count: totalLen))
        }

        // Pre-populate text stream with padding tokens for the source-covered
        // window (the model emits SPM padding while audio is streaming).
        for t in 0..<tSrc {
            tokenCache[0][t + delays[0]] = Int32(cfg.temporal.textPaddingId)
        }

        // Pre-populate **source** (FR Mimi-encoded) codebook streams.
        // Following Moshi/PersonaPlex convention, generated tokens occupy
        // streams 1..nQ ("agent half") and input audio occupies streams
        // 1+nQ..1+2nQ-1 ("user half"). For Hibiki Zero-3B that means source
        // (FR) lives in streams 17..32 — NOT 1..16. Each stream is shifted
        // by `delays[stream]`.
        let sourceCodesHost = sourceCodes.asArray(Int32.self)
        for cb in 0..<nQ {
            let stream = 1 + nQ + cb
            plan.fill(&tokenCache[stream], delay: delays[stream], channel: cb,
                      primer: primer, codes: sourceCodesHost)
        }

        // 3. Generation loop.
        var allTextTokens: [Int32] = []
        var targetTokens: [[Int32]] = (0..<nQ).map { _ in [] }
        var perCodebookHistory: [[Int32]] = (0..<cfg.depformer.numSteps).map { _ in [] }

        let genStart = CFAbsoluteTimeGetCurrent()
        temporal.resetCache()

        // Loop UNTIL the model emits text-EOS (id 2) past the audio-streaming
        // window. Matches Python upstream (run_inference.py:138-187) which
        // keeps stepping until `eos_reached[b]` flips True — Hibiki emits PAD
        // (id 3) during source streaming, then content tokens, then EOS.
        // Stopping at exactly `tSrc + maxDelay` (the previous behavior)
        // truncated the translation mid-sentence: only PAD tokens fit in that
        // window, and the actual content never got a chance to be emitted.
        let textEosId: Int32 = 2  // SPM-48k EOS, matches Python tokenizer.eos_id()
        var emittedEos = false
        var lastGenStep = 0
        for step in 0..<maxSteps {
            if Task.isCancelled { break }
            lastGenStep = step

            // Per upstream Moshi `_step` (moshi/lm.py:698-702):
            //   `positions = (state.offsets % CT)` — uniform read at the
            //   current offset for ALL streams. Init-token substitution
            //   applies when `offset <= delays[k]`.
            // Source codes at frame t are written at `index = t + delays[k]`
            // (lines 91-101), so reading at `step` returns source frame
            // `step - delays[k]` — which is source frame `step` for delay-0
            // streams and `step - 2` for delay-2 streams. That matches
            // Python's effective stream-content view.
            // For generated streams, autoregressive feedback flows through
            // the temporal transformer's KV cache; the discrete-token read
            // at `step` returns init/padding (slot not yet written this
            // step), which the model expects.
            let textTok = step <= delays[0] && step < tokenCache[0].count
                ? textInit
                : tokenCache[0][min(step, tokenCache[0].count - 1)]
            let textTokenArr = MLXArray([textTok]).reshaped([1, 1])

            var audioStreamTokens: [Int32] = []
            for stream in 1..<numStreams {
                let tok = step <= delays[stream] && step < tokenCache[stream].count
                    ? audioInit
                    : tokenCache[stream][min(step, tokenCache[stream].count - 1)]
                audioStreamTokens.append(tok)
            }
            let audioTokens = MLXArray(audioStreamTokens)
                .reshaped([1, numStreams - 1, 1])

            let (hidden, textLogits) = temporal.forward(
                textTokens: textTokenArr,
                audioTokens: audioTokens,
                offset: step
            )

            // Sample text token (with optional repetition penalty).
            // Setting HIBIKI_GREEDY=1 forces argmax for both text and audio
            // (deterministic, useful for debugging quality).
            let greedy = ProcessInfo.processInfo.environment["HIBIKI_GREEDY"] != nil
            let textHistory = Array(allTextTokens.suffix(cfg.sampling.repetitionWindow))
            let textToken: MLXArray
            if greedy {
                textToken = argMax(textLogits.squeezed(axis: 1), axis: -1).asType(.int32)
            } else {
                textToken = sampleTextWithPenalty(
                    logits: textLogits.squeezed(axis: 1),
                    temperature: cfg.sampling.textTemp,
                    topK: cfg.sampling.textTopK,
                    pastTokens: textHistory,
                    penalty: cfg.sampling.textRepetitionPenalty
                )
            }
            eval(textToken)
            let textVal = textToken[0].item(Int32.self)
            // Generated tokens are written one slot ahead so that the next
            // step's read (at index `step+1`) picks up this step's output —
            // matching Python `_step` (lm.py:759-772): state.offsets += 1
            // happens BEFORE the cache scatter, so the write lands at the
            // slot the next iteration will read. Previous behavior wrote at
            // index `step`, leaving the autoregressive read-slot at init
            // forever (model never saw its own previous output).
            if step + 1 < totalLen {
                tokenCache[0][step + 1] = textVal
            }
            allTextTokens.append(textVal)

            // EOS detection: stop once the model emits text-EOS AND we're past
            // the audio-streaming window. Mirrors Python (lm.py:182-187):
            // pre-source-end EOS is ignored (the EOS→PAD weight aliasing in
            // HibikiWeightLoader makes its embedding harmless), only post-
            // source EOS marks generation complete.
            if textVal == textEosId && step >= tSrc {
                emittedEos = true
                break
            }

            // Generate the 16 target codebooks via depformer.
            let targetCodes = depformer.generate(
                temporalHidden: hidden,
                textToken: textToken
            ) { logits, cbIdx in
                if greedy {
                    return argMax(logits, axis: -1).asType(.int32)
                }
                let history = Array(perCodebookHistory[cbIdx].suffix(cfg.sampling.repetitionWindow))
                return sampleTopKWithPenalty(
                    logits: logits,
                    temperature: cfg.sampling.audioTemp,
                    topK: cfg.sampling.audioTopK,
                    pastTokens: history,
                    penalty: cfg.sampling.audioRepetitionPenalty
                )
            }

            // Write **target** (EN, depformer-generated) codebooks into the
            // "agent half" of the stream layout: streams 1..nQ (1..16 for
            // Zero-3B). Following Moshi/PersonaPlex convention, target tokens
            // are written at position `step` directly (no per-stream delay
            // shift) — the upstream Python code writes generated tokens at
            // target_position = offset % CT for ALL streams. The delay only
            // applies to externally provided input (the source codes above).
            let codes = targetCodes[0]   // [16]
            for cb in 0..<nQ {
                let tok = codes[cb].item(Int32.self)
                targetTokens[cb].append(tok)
                perCodebookHistory[cb].append(tok)
                let targetStreamIdx = 1 + cb               // 1..16
                // Write generated target codes one slot ahead (see text
                // write comment above).
                if step + 1 < totalLen {
                    tokenCache[targetStreamIdx][step + 1] = tok
                }
            }
        }
        if verbose {
            let stepsRun = lastGenStep + 1
            let genTime = CFAbsoluteTimeGetCurrent() - genStart
            let msPerStep = stepsRun > 0 ? genTime / Double(stepsRun) * 1000 : 0
            let eosTag = emittedEos ? "EOS" : "cap"
            print("  Generation: \(String(format: "%.2f", genTime))s, " +
                  "\(String(format: "%.1f", msPerStep))ms/step (\(stepsRun) steps, stop=\(eosTag), tSrc=\(tSrc))")
        }

        // 4. Decode target codebooks via Mimi → English audio.
        //
        // CRITICAL: align codebooks by their per-stream delay before decoding.
        // Upstream Moshi `_step` returns codes via `cache.gather(index = (offset
        // - max_delay + delays[k]) % CT)` (lm.py line 778-780). For Hibiki Zero
        // with delays = [text=0, target_cb0=0, target_cb1..15=2], this means
        // the time-T audio frame is composed of:
        //   - cb0 from generation step T
        //   - cb1..15 from generation step T + 2
        // Without this un-shift, cb1..15 would be 2 frames stale relative to
        // cb0, garbling Mimi's reconstruction. PersonaPlex (max_delay=1) is
        // less affected by skipping the un-shift; Hibiki (max_delay=2) is more
        // sensitive.
        let decStart = CFAbsoluteTimeGetCurrent()
        let totalGenSteps = targetTokens[0].count
        let alignedFrames = totalGenSteps - maxDelay   // skip max_delay warm-up
        guard alignedFrames > 0 else { return ([], allTextTokens) }

        // Per-codebook delays for the target half (streams 1..nQ).
        // delays[1 + cb] gives the delay of target codebook cb.
        var flat: [Int32] = []
        flat.reserveCapacity(nQ * alignedFrames)
        for cb in 0..<nQ {
            let delay = delays[1 + cb]
            for t in 0..<alignedFrames {
                let srcStep = t + delay
                flat.append(targetTokens[cb][srcStep])
            }
        }
        let codesArr = MLXArray(flat).reshaped([1, nQ, alignedFrames])
        let decoded = mimi.decode(codesArr)   // [1, 1, samples]
        eval(decoded)

        let numSamples = decoded.shape[2]
        let samples = decoded.reshaped([numSamples]).asArray(Float.self)

        if verbose {
            let decTime = CFAbsoluteTimeGetCurrent() - decStart
            print("  Mimi decode: \(String(format: "%.2f", decTime))s")
            let total = CFAbsoluteTimeGetCurrent() - totalStart
            let dur = Double(numSamples) / Double(cfg.sampleRate)
            print("  Total: \(String(format: "%.2f", total))s, " +
                  "audio: \(String(format: "%.2f", dur))s, " +
                  "RTF: \(String(format: "%.2f", total / max(dur, 0.001)))")
        }
        _ = sourceLanguage   // unused — model auto-detects, kept for API completeness
        return (samples, allTextTokens)
    }

    /// Streaming counterpart that emits `AudioChunk`s as Mimi finishes decoding
    /// each accumulated batch of target frames.
    func translateStream(
        sourceAudio: [Float],
        sourceLanguage: HibikiSourceLanguage = .fr,
        streaming: HibikiStreamingConfig = .default,
        verbose: Bool = false
    ) -> AsyncThrowingStream<AudioChunk, Error> {
        let cfg = self.cfg
        let model = self
        return AsyncThrowingStream<AudioChunk, Error> { continuation in
            Task {
                do {
                    // For v1, run offline translate then emit a single chunk
                    // covering the full output. True streaming via decodeStep
                    // can be added in a follow-up. Note that Hibiki's
                    // synchronous 1:1 generation means we know the full output
                    // duration up front.
                    let (audio, text) = model.translate(
                        sourceAudio: sourceAudio,
                        sourceLanguage: sourceLanguage,
                        verbose: verbose
                    )
                    let chunk = AudioChunk(
                        samples: audio,
                        sampleRate: cfg.sampleRate,
                        frameIndex: 0,
                        isFinal: true,
                        textTokens: text
                    )
                    continuation.yield(chunk)
                    continuation.finish()
                } catch {
                    continuation.finish(throwing: error)
                }
            }
        }
    }
}
