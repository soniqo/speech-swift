# ISSEN-EOT inference in Swift

`IssenEOTCoreMLModel` provides end-of-turn scoring in the `Qwen3ASR` product.
Call it on a worker when VAD reports a pause. Pass the current speaker's
mono Float32 PCM and the input sample rate. The model resamples to 16 kHz
and uses up to 15 seconds of the most recent audio.

## Load the compiled bundle

The Core ML bundle contains the audio encoder, two text stages and the
tokenizer. Load it from a local directory with `fromDirectory(_:)` or from
Hugging Face with `fromPretrained(modelId:)`. The INT8 bundle uses
per-channel weight-only quantization and occupies 1.93 GiB. The FP16
bundle occupies 3.83 GiB. Both default to CPU-only Core ML. Pass
`computeUnits` to select a different compute configuration.

On an M5 Pro, the native Swift profile across 14 audio lengths peaked at
3.48 GiB RSS for INT8 and 3.92 GiB for FP16. Classifier real-time factors
were 0.076 and 0.075. Each profile loaded one bundle in a fresh process.

On five TurnBench development conversations, Core ML classifier RTF was
0.128 for INT8 and 0.174 for FP16. At the replay threshold of 0.30,
both caught 225 of 238 turn ends. INT8 fired on 72 of 202 mid-turn pauses
and FP16 fired on 74.

The `IssenEOTModel` type loads an equivalent local BF16 MLX bundle for
MLX applications.

## Audio and conversation context

```swift
import Foundation
import Qwen3ASR

let bundle = URL(fileURLWithPath: "./issen-eot-coreml", isDirectory: true)
let detector = try await IssenEOTCoreMLModel.fromDirectory(bundle)
let probability = try detector.predict(
    audio: userPCM,
    sampleRate: inputSampleRate,
    context: IssenEOTContext(
        assistantPrompt: previousAssistantUtterance,
        silenceSeconds: observedSilenceSeconds))
```

The score ranges from zero to one. The upstream default threshold is
`0.5`. Tune the threshold against the false cutoff rate and decision delay
for the target use case. Supplying the VAD's observed pause length keeps
the timing field aligned with the actual audio.

`IssenEOTCoreMLModel` conforms to `TurnCompletionProvider`. Attach it to
`VoicePipeline` with `setTurnCompletion(_:)` before starting the pipeline.
The protocol uses audio-only scoring with the reference silence default
of 0.3 seconds. `StreamingVADProcessor` supplies up to eight seconds of
audio. For explicit context and the full window, use `predict` directly.
The pipeline hook runs synchronously on the audio-push thread. Use a
worker for audio pushes when attaching this model.

## Verify against the reference

```bash
swift build --build-tests --disable-sandbox
ISSEN_EOT_INT8_DIR="$PWD/issen-eot-coreml-int8" \
  swift test --skip-build --no-parallel --filter testINT8CoreMLExportMatchesUpstreamOnSpeech
```

The test compares Swift logits against the eager PyTorch release on
completed speech, a truncated turn, audio with text context and a window
cropped to 15 seconds.
