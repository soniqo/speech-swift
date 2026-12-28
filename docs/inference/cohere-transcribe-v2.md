# Cohere Transcribe 2 inference

Use the `CohereTranscribeASR` Swift package product with either of Cohere's published checkpoints. The model downloads on first use and runs on device.

```swift
import CohereTranscribeASR

let model = try await CohereTranscribeV2Model.load(CohereTranscribeV2Variant.nano.modelId)
let text = model.transcribe(audio: samples, sampleRate: 16_000, language: nil)
```

Choose `CohereTranscribeV2Variant.full` for the 2B model. Pass a local checkpoint or MLX bundle directory to `load` to use local files. The decoder uses the verbatim prompt by default. Pass `mode: .clean` for cleaned-up transcription. Passing `nil` for `language` uses the checkpoint's automatic language selection.

```bash
speech transcribe recording.wav --engine cohere --model CohereLabs/cohere-transcribe-2.0
speech transcribe recording.wav --engine cohere --model CohereLabs/cohere-transcribe-2.0-nano
```

Pass an INT8 model ID to the same Swift loader or CLI option to use the smaller MLX weights. [Transcribe 2 INT8](https://huggingface.co/aufklarer/Cohere-Transcribe-2-2B-MLX-8bit) · [Nano INT8](https://huggingface.co/aufklarer/Cohere-Transcribe-2-Nano-MLX-8bit)

```bash
speech transcribe recording.wav --engine cohere --model aufklarer/Cohere-Transcribe-2-2B-MLX-8bit
speech transcribe recording.wav --engine cohere --model aufklarer/Cohere-Transcribe-2-Nano-MLX-8bit
```

The CLI also accepts a local v2 bundle directory. The input is resampled to 16 kHz when necessary. Long recordings are split into chunks of up to 35 seconds at quiet boundaries near each limit.

## Local benchmark

A release build on an Apple M5 Pro ran 50 English FLEURS clips totaling 481.34 seconds. Each model ran in a separate process with one warm-up clip, explicit English, and greedy verbatim decoding. RTF is total inference time divided by total audio duration. On macOS, `/usr/bin/time -lp` reported peak RSS (resident set size) and peak physical footprint. [FLEURS dataset](https://huggingface.co/datasets/google/fleurs)

| Model | WER | CER | RTF | First token, median / p95 | Peak RSS | Peak physical footprint |
|---|---:|---:|---:|---:|---:|---:|
| Transcribe 2 BF16 | 4.32% | 1.86% | 0.0153 | 86 ms / 122 ms | 4.08 GiB | 5.83 GiB |
| Transcribe 2 INT8 | 4.14% | 1.67% | 0.0125 | 74 ms / 96 ms | 2.45 GiB | 3.82 GiB |
| Transcribe 2 Nano BF16 | 4.59% | 1.97% | 0.0066 | 28 ms / 36 ms | 0.93 GiB | 2.33 GiB |
| Transcribe 2 Nano INT8 | 4.59% | 1.97% | 0.0053 | 24 ms / 31 ms | 0.59 GiB | 1.88 GiB |

[Model architecture and release benchmarks](../models/cohere-transcribe-v2.md)
