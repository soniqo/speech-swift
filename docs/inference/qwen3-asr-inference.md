# ASR Inference Pipeline ([Qwen3-ASR](https://arxiv.org/abs/2601.21337))

## Overview

```
Audio (16kHz) → [Preprocessing] → [Audio Encoding] → [Text Generation] → Transcription
                 ~5% time          ~20% time           ~75% time
```

## Loading an MLX bundle from a subfolder

Pass the repository-relative `subfolder` when an MLX export shares a Hugging
Face repository with other formats. Oruk Fourier 2B specializes in English and
the weights are licensed CC BY-NC 4.0. [Model card](https://huggingface.co/oruk/oruk-fourier-2b)

```swift
import Qwen3ASR

let model = try await Qwen3ASRModel.fromPretrained(
    modelId: "oruk/oruk-fourier-2b",
    subfolder: "mlx/8bit"
)
```

A custom `cacheDir` points to the repository cache root. The selected folder
supplies `config.json`, `vocab.json`, and the safetensors weights. Include the
index and each shard when using a sharded export. `merges.txt` and
`tokenizer_config.json` are used when present. The selected config must describe
the supported 0.6B or 1.7B Qwen3-ASR architecture with 4-, 5-, or 8-bit affine
quantization and a group size of 64. `offlineMode: true` loads a complete bundle
from this layout. The repository-root config is fetched when available for Hub
attribution and is optional for cached loading.

## Stage 1: Preprocessing (AudioPreprocessing.swift)

Converts raw audio to a mel spectrogram `[128, T]` using Accelerate framework.

- Exact 400-point STFT at 16 kHz with a periodic Hann window and a 160-sample hop
- Real and imaginary DFT components via two batched `vDSP_mmul` products; the Hann window is folded into cached `[400, 201]` matrices
- Reusable scratch buffers cover at most 256 frames, bounding temporary STFT storage on long recordings
- Slaney-normalized mel filterbank via `vDSP_mmul`, using 201 frequencies (`k * fs / 400`)
- Log-mel via `vDSP_vclip` + `vvlog10f` (vForce vectorized)
- Windowed DFT matrices and mel filters precomputed once in `init()`
- The raw (`MelFeatures`) and MLX (`MLXArray`) paths share the same power-spectrum helper

The exact transform corrects the previous 512-point zero-padding and power-scaling error. These features feed Qwen3-ASR and both forced-aligner runtimes, so correcting them can change transcripts and word times.

## Stage 2: Audio Encoding (AudioEncoder.swift)

18-layer transformer with block attention over chunked mel features.

- Self-attention via `MLXFast.scaledDotProductAttention` (Metal kernel)
- Sinusoidal position embeddings cached by sequence length
- Block attention mask via MLXArray broadcast (`blockIds .== blockIds^T`)

## Stage 3: Text Generation (QuantizedTextDecoder.swift)

28-layer quantized Qwen3 decoder with GQA and RoPE.

- RoPE via `MLXFast.RoPE` (fused Metal kernel)
- GQA via `MLXFast.scaledDotProductAttention` (native GQA support, no manual tiling)
- Causal mask: `nil` for autoregressive steps (seqLen=1), broadcast for prefill
- **Prefill** (seqLen > 1): all prompt tokens in one forward pass
- **Decode** (seqLen = 1): SDPA uses optimized T_q=1 Metal kernel
- **Greedy fast path** (default options): decode loop is double-buffered via `MLX.asyncEval` — step N+1's forward pass is queued *before* step N's token syncs to CPU, so host-side EOS check and append overlap with GPU work. Bit-identical to the legacy loop (snapshot-tested); ~5 % faster on long-form audio (1.7B-8bit, 71 s clip)
- **Batched greedy decode** (`transcribeBatch` / `audio transcribe-batch --batch-size N`): the default batch path keeps per-row decoder forwards serial for correctness, but syncs the whole `[B, 1]` token tensor once per decode step instead of doing B scalar `.item()` calls. On repeated 10s chunks with the 0.6B 4-bit model, batch size 6 improved aggregate inference time from 3.95s to 3.55s for 24 chunks (+11.3%). The true `[B,1,H]` MLX decoder forward remains gated behind `QWEN3_ASR_EXPERIMENTAL_BATCH_DECODE=1` until row-level bit-exactness is resolved.

## Favoring overlapping phrases

To favor names and domain terms in the Swift MLX API, create a `HotwordSet`
once and pass it to each transcription.

```swift
let places = HotwordSet(phrases: [
    .init("New York", score: 2),
    .init("New York City", score: 1.5),
    .init("York Times", score: 2)
])
let text = model.transcribe(audio: samples, sampleRate: 16000, hotwords: places)
```

After “New York”, the decoder can stop, continue with “City”, or follow the
overlapping “York Times” match. A match never forces another word. When several
phrases favor the same token, only the largest bonus applies. Scores default
to 2 and are added to token logits before n-gram masking and sampling. Large
bonuses can introduce words that were never spoken.

Matching is case-sensitive and starts fresh for each transcript. The set caches
tokenizations with and without a leading space. Empty phrases, invalid scores
(nonpositive or nonfinite), and phrases the tokenizer cannot encode faithfully
are ignored. A nil or empty set preserves the default decoding path.

Use `Qwen3DecodingOptions(hotwords: places)` with the options-based,
cancellation-aware, or batch APIs. Hotwords require per-token synchronization
and can make decoding slower.

### Command line

Use `speech transcribe` with the default Qwen3 MLX engine and without
`--stream`. Pass a comma-separated list, a UTF-8 file, or both. You can also
use `--context` to supply a separate prompt.

```bash
speech transcribe recording.wav --hotwords "New York,New York City,York Times"
speech transcribe recording.wav --hotwords-file vocabulary.txt
```

In `vocabulary.txt`, put one phrase on each line. A score is optional.

```text
New York
New York City:2.5
York Times
```

Blank lines are skipped. The last colon on a line introduces a positive,
finite score. For a phrase containing a colon, include an explicit score.
Inline phrases and file entries without a score use the default of 2.

## Decoder Options

`transcribe(audio:sampleRate:options:)` accepts a `Qwen3DecodingOptions`
struct that exposes the HuggingFace-style decoding knobs:

| Field | Default | Notes |
|---|---|---|
| `hotwords` | `nil` | Reusable phrase bonuses for the MLX decoder. |
| `maxTokens` | `448` | Cap on decoder output per chunk. |
| `language` | `nil` | Hint; `nil` → auto-detect. |
| `context` | `nil` | Prefix prepended to the decoder prompt. |
| `contextPrefix` | `nil` | Saved decoder state for the start of `context`; see [Reusing a long context](#reusing-a-long-context). |
| `repetitionPenalty` | `1.0` | HF divisor; `1.1`–`1.3` typical. Positive logits divide, negative logits multiply — matches the HF sign-aware branch so the penalty always reduces the probability of the already-generated token. |
| `noRepeatNgramSize` | `0` | Masks tokens that would form a repeated n-gram of this size. `0` disables. |
| `temperature` | `0.0` | `0` = greedy (argmax). `> 0` = sample via Gumbel-max (`argmax(logits/T + Gumbel(0,1)) ~ softmax(logits/T)`). |

Short clips with default settings use the greedy fast path. For clips longer
than 15 seconds, the default adaptive policy sets `noRepeatNgramSize` to 3
and switches to the per-token loop. Hotwords also use that loop.

The canonical defence against "percent percent percent..." loops on silence
or ambiguous audio is `repetitionPenalty = 1.15`:

```swift
let text = model.transcribe(
    audio: samples,
    sampleRate: 16000,
    options: Qwen3DecodingOptions(repetitionPenalty: 1.15)
)
```

For single recordings, use `try model.transcribeThrowing(audio: audio, sampleRate: 16000)` to distinguish an MLX error from silence. If MLX reports an error, `transcribe(...)` returns an empty string. On iOS, loading Qwen3-ASR no longer pins GPU memory automatically.

The legacy overload `transcribe(audio:sampleRate:language:maxTokens:context:)`
remains available and forwards into the new path with default options.

### Reusing a long context

Every `transcribe` call reads `context` again before it reaches the audio. When
many calls share a long context, such as a vocabulary list, read it once:

```swift
let vocabulary = terms.joined(separator: "\n")
let prefix = model.makeContextPrefix(vocabulary)

let text = model.transcribe(
    audio: samples,
    sampleRate: 16000,
    options: Qwen3DecodingOptions(
        context: vocabulary + "\n" + previousText,
        contextPrefix: prefix
    )
)
```

`context` must still hold the full text. The call reuses the leading tokens it
shares with the prefix and computes the rest, so put the part that changes last.
A prefix that does not match, or that another model built, is ignored.

Very short contexts are not reused, because MLX rounds differently on inputs under
33 tokens and that can change the transcript. `makeContextPrefix` returns `nil` for
them, which is safe to pass on.

The prefix stays in memory until the caller releases it; `byteCount` reports how
much. The batched greedy decoder does not use it.

## Batched Chunk Decode

`transcribeBatch(audios:sampleRate:language:maxTokens:context:options:)`
adds a throughput-oriented API for offline ASR workloads that already split
long recordings into fixed-duration chunks:

```swift
let texts = model.transcribeBatch(
    audios: chunks,
    sampleRate: 24000,
    language: "en"
)
```

By default this API preserves the same per-chunk greedy semantics as
`transcribe(audio:)`, while sharing one CPU token synchronization across the
batch at each decode step.

The batch API decodes each chunk separately when any of these options
requires access to the logits on the CPU at every step:

- `repetitionPenalty != 1.0`
- `noRepeatNgramSize > 0`
- `temperature > 0.0`
- A nonempty hotword set

The gate is `Qwen3ASRModel.isGreedyFastPath`, locked in by unit tests in
`Tests/Qwen3ASRTests/Qwen3ASRBatchedDecodeTests.swift` (one per non-greedy
flag) and an E2E `testBatchFallsBackToSerialForNonGreedyOptions` that asserts
batched output equals per-chunk serial output when non-greedy options are set.

The experimental MLX decoder batch can be enabled with
`QWEN3_ASR_EXPERIMENTAL_BATCH_DECODE=1` while developing the true
batched-GEMM scheduler. It currently truncates row 1 at batch size 2 on
repeated identical chunks; that bug is locked in by
`E2EQwen3ASRExperimentalBatchedDecodeTests` so the gate is a hard constraint,
not a soft warning.

The current experimental true-batch path batches only equal-length encoder
outputs. Mixed-duration inputs are grouped by encoder sequence length, decoded
bucket by bucket, and returned in the caller's original order. This matches
fixed-duration chunking and avoids silently leaving padding keys in the KV
cache during decode.

CLI usage:

```bash
audio transcribe-batch ./chunks --engine qwen3 --model 1.7B-8bit --batch-size 4
```

The JSONL output exposes both per-row and per-batch timings:

- `time` / `rtf` — per-row inference time and RTF. The default path runs
  decoder forwards serially per row, so this is the group elapsed split
  evenly across rows in the batch. It is an attribution, not a measured
  per-row wall-clock.
- `batch_time` / `batch_rtf` — true wall-clock for the whole group; use
  these when computing aggregate throughput.

Experimental batched decoder run:

```bash
QWEN3_ASR_EXPERIMENTAL_BATCH_DECODE=1 \
  audio transcribe-batch ./chunks --engine qwen3 --model 1.7B-8bit --batch-size 4
```

For mixed speech pipelines, batch Qwen3-ASR within MLX rather than trying to
run multiple MLX models concurrently in one process. MLX uses a single GPU
dispatch queue; CoreML-backed models can run on the Neural Engine in parallel,
but this Qwen3-ASR decoder optimization is specifically an MLX/GPU path.
## CoreML Encoder Backend (CoreMLEncoder.swift)

The CoreML port of the audio encoder (`aufklarer/Qwen3-ASR-CoreML`) ships a model exported with the same **chunked block attention** the upstream PyTorch model is trained with (100-frame mel chunks → 13 tokens after 3× stride-2 conv, attention restricted to 800-frame / 8-chunk windows). The export uses a **single fixed mel shape** instead of `EnumeratedShapes` and signals real audio length through a dedicated input/output pair so the downstream consumer can slice the padded embeddings to the un-padded count.

### Interface

```
Inputs
  mel          MultiArray<Float32>  shape [1, 128, 3000]
  mel_length   MultiArray<Int32>    shape [1]
                  Number of real mel frames in mel; remaining frames
                  are zero-padded and masked out by the in-graph
                  block-attention bias.

Outputs
  audio_embeddings  MultiArray<Float16>  shape [1, 390, 1024]
  output_length     MultiArray<Int32>    shape [1]
                  Number of real audio tokens. Callers should iterate
                  only embeddings[:, :output_length, :].
```

The 8× conv stride downsamples 3000 mel frames to up to 390 audio tokens. For shorter audio the in-graph mask discards the trailing chunks; `output_length` returns the precise real count (e.g. 64 tokens for a 4.9 s clip).

### Swift consumer

`CoreMLEncoder.encode(_:)` returns `(embeddings: MLXArray, outputLength: Int)`. `CoreMLASRModel.transcribe` uses `outputLength` directly as `numAudioTokens` when chunking the audio prefill into the decoder; this replaces the previous `ceil(realMelFrames / 8)` heuristic with the model-reported truth. `outputLength` is clamped to the embeddings tensor's own token extent, so a re-export whose in-graph length formula outran its output tensor throws instead of handing callers an out-of-range index.

### Consuming `audio_embeddings`

`audio_embeddings` is **Float16**, and ANE may hand it back with padded row strides. Never read it with `assumingMemoryBound(to: Float.self)` — that walks the buffer at twice the real element stride, which both corrupts every value and runs off the end of the allocation at row 195 of 390 (~15 s of audio). Go through one of:

| Entry point | Use when |
|---|---|
| `CoreMLTextDecoder.audioEmbeddingsToFloatArray(_:count:)` | Bulk: the whole audio run at once, for batched prefill. This is what `transcribeWithoutMLX` uses. |
| `CoreMLTextDecoder.audioEmbeddingFromMultiArray(_:at:)` | A single row. |
| `CoreMLEncoder.encode(_:)` (MLXArray overload) | The MLX path — `multiArrayToMLXArray` converts. |

All three are dtype- and stride-aware and bounds-check against the tensor's real extent.

### Which path is MLX-free

Only `CoreMLASRModel.transcribeWithoutMLX(...)` (and its wrapper `transcribeBackgroundSafe(...)`) is free of MLXArray operations end to end, so it is the one that is safe under iOS background execution. `CoreMLASRModel.transcribe(...)` dispatches all three models through CoreML but still round-trips through MLXArray for mel extraction and encoder output, both of which evaluate on Metal.

### Text embedding compute units

Use `embeddingComputeUnits: .cpuOnly` to load the text embedding on the CPU
and skip Neural Engine compilation for that model. The encoder and both
decoder parts use their own settings. Omitting `embeddingComputeUnits` makes
the embedding inherit `decoderComputeUnits` from `CoreMLASRModel.fromPretrained`.

```swift
import Qwen3ASR

let model = try await CoreMLASRModel.fromPretrained(
    embeddingComputeUnits: .cpuOnly
)
```

`CoreMLTextDecoder.load` and `CoreMLTextDecoder.fromPretrained` accept the
same override and use their `computeUnits` argument when it is omitted.

### Why the rebuild

The previous export ran **unmasked global self-attention** over mel padded to enumerated buckets `[100, 200, 400, 600, 800, 1000, 1500, 2000, 3000]`. Trailing zero-padded mel frames contaminated the real audio embeddings via attention, and the text decoder emitted `<|im_end|>` right after the first sentence-final period — 24.88% WER on LibriSpeech test-clean vs 1.82% for the same 0.6B-8bit weights via MLX. The rebuilt export brings WER on the same fixture to **3.02%** and is ~4.7× faster (24 ms vs 113 ms per call on M5 Pro).

## Performance

| Model | Framework | WER% | RTF | xRT |
|-------|-----------|------|-----|-----|
| Qwen3-ASR 1.7B (MLX, 8-bit) | MLX Swift | 1.52 | 0.033 | 30.5× |
| Qwen3-ASR 0.6B (MLX, 8-bit) | MLX Swift | 1.82 | 0.015 | 66.0× |
| Qwen3-ASR 0.6B (MLX, 4-bit) | MLX Swift | 2.20 | 0.012 | 85.6× |
| Qwen3-ASR 0.6B (CoreML INT8) | CoreML (ANE+CPU) | 3.02 | 0.098 | 10.2× |

M5 Pro, 48 GB; LibriSpeech test-clean n=200; isolated per-engine. See [docs/benchmarks/asr-wer.md](../benchmarks/asr-wer.md) for the full cross-engine table including WhisperKit, Parakeet, Omnilingual, and Nemotron.

## Streaming / Partial Transcription

Qwen3-ASR operates in batch mode only. The entire audio input is processed in a single forward pass — there is no streaming or partial transcription support. The audio encoder uses block attention over the full mel spectrogram, and the text decoder generates tokens autoregressively conditioned on the complete encoder output.

For long-form audio (> 15 s) and real-time transcription use cases, use [`StreamingASR.transcribeStream(...)`](https://github.com/soniqo/speech-swift/blob/main/Sources/Qwen3ASR/StreamingASR.swift) — it VAD-segments the input at silence boundaries with a `maxSegmentDuration` force-split safety net (default 10 s), so each segment hits the greedy fast path instead of the slow-path escalation that batch `transcribe(...)` engages on inputs over `longInputThresholdSeconds` (default 15 s). Streaming also avoids the per-segment encoder peak that long batch inputs incur on memory-constrained devices.

## Cooperative Cancellation

`transcribeCheckingCancellation(audio:sampleRate:options:)` is the task-cancellation entry point for the MLX pipeline. It decodes exactly like `transcribe(audio:sampleRate:options:)` but checks Swift task cancellation before feature extraction, before the audio encoder, before decoder prefill, and before every decoder step on both the greedy and the repetition-aware paths. Once cancellation is observed at a checkpoint it throws `CancellationError` instead of returning a partial transcript.

Cancellation latency is bounded by the MLX work already in flight — one encoder/prefill evaluation or one token step; Metal kernels cannot be preempted. The synchronous `transcribe(...)` overloads and `transcribeBatch(...)` retain their non-throwing behavior and are not task-cancellation entry points: a caller that transcribes inside an already-cancelled task still receives the full transcript.

`speech-server` routes Qwen3-ASR requests through the cancellation-aware entry point, so cancelling the task running Qwen3-ASR transcription stops decoding at the next checkpoint instead of continuing to EOS. Disconnect handling must propagate cancellation to that task.

## MLX Cache Budget

Loading an MLX Qwen3-ASR model bounds MLX's process-wide pool of reusable
Metal buffers. The 0.6B variant uses `min(1 GiB, physical RAM / 8)`; the
1.7B variant uses `min(4 GiB, physical RAM / 4)`. These ceilings apply to
cached scratch buffers, not active model weights or the total process
footprint. Other MLX models in the same process share this pool.

Every loaded Qwen3-ASR instance registers its ceiling. The tightest live
ceiling and the caller's existing `MLX.Memory.cacheLimit` determine the
effective limit. Unloading instances in any order preserves the remaining
models' ceilings; releasing the last instance restores the caller's budget.
Registrations are also released when instances are destroyed. A tighter
limit set by the caller while models are loaded is preserved on unload.

Single-input transcription clears reusable MLX buffers when its decoder
returns or throws, including cancellation inside the decoder. Active arrays
and model weights remain loaded. `transcribeBatch` shares the same cache
ceiling; its greedy batch decoder does not clear the pool after each batch.
No transcription options or CLI flags change.

Clearing the pool reduces retained memory but requires new allocations on
later requests, so short requests can take longer. Waiting for submitted
decoder work to finish makes cleanup deterministic, including cancellation.
See the [cache regression probe](../benchmarks/qwen3-asr.md) for measured
memory and latency tradeoffs; results depend on hardware, model, and audio.

## Language Detection

The model automatically detects the spoken language from the audio content. No language hint or locale parameter is required. The text decoder emits a language token at the start of generation, followed by the transcribed text. Supported languages include English, Chinese, Japanese, Korean, and many European languages.

## Model Architecture Reference

See [docs/models/asr-model.md](../models/asr-model.md) for detailed architecture documentation including layer dimensions, weight formats, and quantization details.

## Optional managed inference

Import `Qwen3ASRRuntime` to use `Qwen3ASRDescriptors.small`, `.large`, or
`.coreML` with serialized loading, inference, cancellation and unloading.
The CLI MLX/full-CoreML paths and server Qwen3-ASR routes share this adapter.
The native hybrid API remains available. See [runtime contracts](model-runtime.md).
