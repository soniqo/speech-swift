# Riva Translate in Swift

Add the `RivaTranslation` product from the Speech Swift package to your target. On Apple silicon, `fromPretrained()` downloads and caches the MLX bundle on first use. Later translations run on device.

```swift
import RivaTranslation

let translator = try await RivaTranslator.fromPretrained()
let german = try await translator.translate("The door is open.", from: "en", to: "de")
// Die Tür ist offen.
```

Use `RivaTranslator.load(from: directory)` to load a local bundle by file URL. The directory needs `config.json`, the MLX safetensors, `tokenizer.json`, `tokenizer_config.json`, and the standalone `chat_template.jinja`.

## Languages and input

Pass explicit source and target codes. English (`en`) is one side of each supported pair. The v2 template covers 36 non-English locales, including Simplified Chinese (`zh` or `zh-CN`), Traditional Chinese (`zh-TW`), European Spanish (`es` or `es-ES`), Latin American Spanish (`es-US`), Brazilian Portuguese (`pt` or `pt-BR`), and European Portuguese (`pt-PT`, as a target). Unsupported pairs throw `RivaTranslationError.unsupportedLanguagePair`.

The default cap is 512 generated tokens. `maxTokens` can set a different positive cap within the remaining portion of the model's 8,192-token context. Prompts that fill the context throw `RivaTranslationError.contextLimitExceeded`. Whitespace-only input returns an empty string. The runtime serializes translations for each loaded model and cooperates with task cancellation.

The shared MLX cache coordinator caps spare buffers at 256 MiB during model loading and translation. Riva releases its cap when the operation ends.

To translate speech, transcribe the audio with an ASR model first, then pass the transcript and its language to `translate`.

## MLX export measurements

The 4-bit export was measured with MLX-LM 0.32.2 on an Apple M5 Pro. Timing used 200 FLEURS text requests covering English↔German and English↔French with greedy decoding and batch size 1. [Model card and settings](https://huggingface.co/aufklarer/Riva-Translate-4B-Instruct-v2-MLX-4bit)

| Metric | Result |
|---|---:|
| First token, median / p95 | 148 ms / 244 ms |
| Output throughput, including prompt processing | 42.4 tokens/s |
| Peak process footprint | 2.80 GiB |
| Translation-only RTF against source audio duration | 0.072 |
| FLORES-101 English→German devtest, 1,012 sentences | 35.35 sacreBLEU (13a), 60.53 chrF++ |

## Swift verification

A Swift release build and MLX-LM 0.32.2 ran the same 200 FLEURS requests on an Apple M5 Pro after warming up each language pair. The Swift cache ceiling reduced peak physical footprint from 5.54 to 2.87 GiB, and all 200 translations matched the Swift run before the cache change.

| Metric | Swift | MLX-LM |
|---|---:|---:|
| chrF++ | 63.73 | 63.83 |
| Translation-only RTF | 0.0708 | 0.0738 |
| Request latency p50 / p95 | 739 / 1,150 ms | 792 / 1,194 ms |
| Peak RSS | 2.37 GiB | 2.63 GiB |
| Peak physical footprint | 2.87 GiB | 2.78 GiB |

[Model architecture and weight format](../models/riva-translate.md)
