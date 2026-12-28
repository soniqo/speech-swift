# Parakeet TDT ASR

CoreML-based automatic speech recognition using NVIDIA's Parakeet-TDT 0.6B v3.

## Architecture

**FastConformer Encoder**: 24-layer conformer with depthwise-separable convolutions and 8x subsampling. Input: 128-dim mel spectrogram at 16kHz. Output: 1024-dim encoded representations.

**TDT Decoder**: Token-and-Duration Transducer — an extension of RNN-T that adds a duration prediction head alongside the standard token prediction head.

- **Prediction network**: 2-layer LSTM (640 hidden) predicts from previously emitted tokens
- **Joint network**: Combines encoder and prediction outputs, produces dual logits:
  - Token logits (8193 classes: 8192 SentencePiece tokens + 1 blank)
  - Duration logits (5 classes: `[0, 1, 2, 3, 4]` frames to advance)

### TDT Decoding Algorithm

Standard RNN-T always advances 1 encoder frame on blank. TDT enhances this:

```
t = 0
while t < encoded_length:
    (token_logits, dur_logits) = joint(encoder[t], decoder_state)
    token = argmax(token_logits)
    if token == blank:
        t += 1
    else:
        if vocabulary.is_text_token(token):
            emit(token)
        duration = duration_bins[argmax(dur_logits)]
        t += max(duration, 1)
        decoder_state = lstm(token, decoder_state)
```

Transcript filtering is derived from the vocabulary: angle-bracket control tokens are hidden,
while ordinary text tokens are emitted regardless of their numeric ID. This preserves the digit
tokens `0`–`9` at IDs 234–243. Every non-blank token still updates the prediction-network state,
including hidden control tokens. This variable-rate alignment is more accurate and efficient than
fixed-rate RNN-T.

## CoreML Models

The model is split into 3 CoreML sub-models for optimal compute unit placement:

| Model | Compute | Quantization | Purpose |
|-------|---------|--------------|---------|
| `encoder.mlmodelc` | CPU + Neural Engine | INT8 palettized | Mel → 1024-dim encoded features |
| `decoder.mlmodelc` | CPU + Neural Engine | None | LSTM prediction network |
| `joint.mlmodelc` | CPU | None | Dual-head token + duration logits |

The table shows the default compute choices on a physical device. The shipped joint models apply softmax and log in FP16. On the Neural Engine, small token probabilities can round to zero before the log, erasing the score differences that the decoder needs. The runtime keeps the joint on CPU by default and allows CPU + GPU for the joint when requested through `SPEECH_COREML_COMPUTE_UNITS=cpuAndGPU` or `all`.

Default model (`aufklarer/Parakeet-TDT-v3-CoreML-INT8-30s`):
- **INT8** palettized encoder — ~50% size reduction, best quality/speed balance
- **Single fixed shape** (3000 mel frames = 30s), not EnumeratedShapes — so it loads on any CoreML compute unit (CPU-only, GPU, or Neural Engine) without the heavy multi-shape compile. Audio longer than 30s is window-chunked in `transcribeAudio`. The `aufklarer/Parakeet-TDT-v3-CoreML-INT8-iOS-5s` variant (fixed 500 frames = 5s) trades a smaller window for lower runtime memory on iOS.

The `-30s` and `-iOS-5s` builds target iOS17 and ANE-compile cleanly on M5 — single-shape sidesteps the BNNS validator issue that hit the older EnumeratedShapes builds. New builds from this converter use `ct.target.iOS18`, since iOS18 is needed for the multi-encoder repo (below) to avoid the same validator path on EnumeratedShapes-style dynamic `tile` ops.

Parakeet Ultra is an opt-in variant with Moondream's post-trained v3 encoder, predictor, and joint weights. Its Core ML bundle uses a fixed 3,000-frame input, an 8-bit palettized encoder, and FP16 decoder and joint. It produces the same 8,193 token logits and five duration logits as v3. Swift computes the mel features and splits long recordings into 30-second windows. [Moondream model card](https://huggingface.co/moondream/parakeet-ultra)

The legacy multi-encoder repo `aufklarer/Parakeet-TDT-v3-CoreML-INT8` ships three single-shape encoders in one directory:

| File | Shape | Use |
|------|-------|-----|
| `encoder.mlmodelc` | 3000 frames (30s) | default — same shape as `-30s` |
| `encoder_5s.mlmodelc` | 500 frames (5s) | shortest window, smallest per-call cost |
| `encoder_15s.mlmodelc` | 1500 frames (15s) | mid window for conversational chunks |

Pick via `encoderVariant:` on `fromPretrained`:

```swift
// default encoder.mlmodelc (30s)
let model = try await ParakeetASRModel.fromPretrained(modelId: "aufklarer/Parakeet-TDT-v3-CoreML-INT8")

// shape-specific variant
let m5 = try await ParakeetASRModel.fromPretrained(
    modelId: "aufklarer/Parakeet-TDT-v3-CoreML-INT8",
    encoderVariant: "5s")
```

EnumeratedShapes is no longer used: iOS18's MIL validator rejects the dynamic `tile` reps that the FastConformer pad-mask emits when the time dim is symbolic. Single-shape variants side-step that.

Mel preprocessing (pre-emphasis, STFT, mel filterbank, normalization) is done in Swift using Accelerate/vDSP — no CoreML preprocessor model needed. Decoder and joint are small enough that quantization isn't necessary.

## Audio Preprocessing

- Sample rate: 16kHz
- Mel bins: 128
- n_fft: 512, hop: 160, win: 400
- Window: symmetric Hann, centered within the FFT frame
- Pre-emphasis: 0.97 (applied in Swift via vDSP)
- Power spectrum: scaled by `0.25` to compensate for vDSP's real-forward FFT amplitude factor of 2
- Log features: `log(mel + 2^-26)`, retaining the package's legacy power-to-floor ratio after the FFT correction; the explicit internal NeMo reference calibration uses `2^-24`
- Normalization: per-feature statistics over each primary window's valid frames; constant windows and padding are zeroed. An empty original short-encoder window can retry with feature statistics from a bounded 30-second context.
- Long recordings: PCM windows are preprocessed independently. Five-second encoders retain the original cuts and add overlapping context; `WindowStitcher.swift` joins matching words using absolute emission times and preserves their token probabilities. Conflicting phrases are compared using mean log word confidence, so a later match cannot discard a stronger primary phrase; stronger context can still repair uncertain primary text. Confidence checks are limited to the overlap. Primary buffers are bounded by the encoder window, and retry features are bounded by 30 seconds. All inference passes run sequentially. Longer encoders retain consecutive windows.
- TDT movement: duration-zero non-blank tokens retain the frame; blanks move by at least one frame, with a ten-symbol per-frame limit
- Word timing: token starts plus predicted durations, with attached punctuation ending at the preceding text token

## CLI Usage

```bash
# Transcribe with Parakeet (CoreML, fast on Neural Engine)
speech transcribe --engine parakeet audio.wav

# Transcribe with Qwen3 (MLX, default)
speech transcribe audio.wav
speech transcribe --engine qwen3 audio.wav
```

## Performance

Encoder-only forward on M5 Pro / macOS 26.5 (warm best of 5, swift JIT process):

| Shape | Compute | Warm | RTF | Peak RSS |
|-------|---------|------|-----|----------|
| 3000 (30s) | ANE | 74 ms | 0.0025 | 820 MB |
| 3000 (30s) | GPU | 34 ms | 0.0011 | 1363 MB |
| 1500 (15s) | ANE | 24 ms | 0.0016 | 784 MB |
| 500  (5s)  | ANE |  8 ms | 0.0016 | 765 MB |
| 500  (5s)  | GPU | 16 ms | 0.0031 | 1326 MB |

Short clips (5s) favor ANE — 2× faster and ~560 MB less peak RSS than GPU. Long clips (30s) favor GPU on warm throughput. macOS now defaults to `.cpuAndNeuralEngine` with `.cpuAndGPU` fallback; pick the matching `encoderVariant:` for short voice-pipeline chunks.

Implementation notes:
- Mel preprocessing uses vectorized Accelerate/vDSP (pre-emphasis, normalization).
- Decode loop uses memcpy, memset, and vDSP argmax to minimize scalar overhead.
- ANE first inference includes BNNS graph compile (~5–11 s) which CoreML caches on disk under `com.apple.e5rt.e5bundlecache` for subsequent process launches.

## Model Weights

- [aufklarer/Parakeet-TDT-v3-CoreML-INT8-30s](https://huggingface.co/aufklarer/Parakeet-TDT-v3-CoreML-INT8-30s) — default (single fixed 30s shape)
- [aufklarer/Parakeet-Ultra-CoreML-INT8-30s](https://huggingface.co/aufklarer/Parakeet-Ultra-CoreML-INT8-30s) — opt-in Ultra variant (single fixed 30s shape)
- [aufklarer/Parakeet-TDT-v3-CoreML-INT8-iOS-5s](https://huggingface.co/aufklarer/Parakeet-TDT-v3-CoreML-INT8-iOS-5s) — iOS (single fixed 5s shape, lower memory)
- [aufklarer/Parakeet-TDT-v3-CoreML-INT8](https://huggingface.co/aufklarer/Parakeet-TDT-v3-CoreML-INT8) — multi-encoder repo (`encoder.mlmodelc` 30s, `encoder_5s.mlmodelc`, `encoder_15s.mlmodelc`)

## Thread Safety

- `ParakeetConfig` — `Sendable` (immutable value type)
- `ParakeetVocabulary` — `Sendable` (immutable dictionary)
- `ParakeetASRModel` — NOT thread-safe (LSTM decoder state). Create separate instances for concurrent use.
- CoreML `MLModel.prediction()` is thread-safe for stateless models, but the TDT decode loop manages LSTM h/c state as local variables (safe per-call, not re-entrant).
