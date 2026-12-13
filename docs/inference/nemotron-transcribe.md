# Nemotron 3.5 Transcribe inference

Use the `nemotron-transcribe` engine to transcribe a complete recording on Apple Silicon. It returns plain text in the spoken language. [Nemotron 3.5 Transcribe 30B-A4B MLX NVFP4 checkpoint](https://huggingface.co/aufklarer/Nemotron-3.5-Transcribe-30B-A4B-MLX-NVFP4)

The `nemotron` engine handles live audio. [Nemotron Streaming guide](nemotron-asr-streaming.md)

## CLI

```bash
speech transcribe recording.wav --engine nemotron-transcribe
speech transcribe recording.wav --engine nemotron-transcribe --model /path/to/checkpoint
speech transcribe recording.wav --engine nemotron-transcribe \
  --language en --context "Luna, wrestlers"
```

`--model` accepts a Hugging Face model ID or a local checkpoint directory. With the default model ID the first run downloads about 20.04 GB. Supply `--language` when you know the spoken language and `--context` to provide names or terminology.

## Swift

```swift
import AudioCommon
import NemotronTranscribeASR

let model = try await NemotronTranscribeModel.fromPretrained()
let audio = try AudioFileLoader.load(url: recordingURL, targetSampleRate: 16_000)
let transcript = try model.transcribeText(
    audio: audio,
    sampleRate: 16_000,
    language: "en",
    context: "Luna, wrestlers"
)
```

Use `NemotronTranscribeModel.load(from:)` with a local directory. The SDK resamples PCM to 16 kHz if needed. The 65,536-token context includes the audio embeddings, prompt, and generated text.

## Published checkpoint measurements

The model card reports the following results for MLX Audio 0.6.10 and MLX 0.32.5 on an Apple M5 Pro with 48 GiB of unified memory. The run covered 50 English FLEURS clips totaling 481.34 seconds after warm-up.

| WER | CER | RTF | First token p50 / p95 | Peak RSS | Peak physical footprint |
|---:|---:|---:|---:|---:|---:|
| 6.03% | 4.18% | 0.0867 | 232 / 604 ms | 2.01 GiB | 23.89 GiB |

[Published model card and benchmark method](https://huggingface.co/aufklarer/Nemotron-3.5-Transcribe-30B-A4B-MLX-NVFP4)
