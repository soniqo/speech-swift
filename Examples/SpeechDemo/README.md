# SpeechDemo

A minimal SwiftUI macOS app demonstrating the Qwen3 Speech library: mic recording with ASR transcription and text-to-speech synthesis with playback.

## Requirements

- macOS 15+ (Sequoia)
- Apple Silicon (M1 or later)
- Xcode 16+

## Build & Run

1. Open `Examples/SpeechDemo/` in Xcode (File > Open, select this folder)
2. Xcode resolves the SPM dependency on the parent `Qwen3Speech` package automatically
3. Select the `SpeechDemo` scheme and press Run

### Entitlements (Xcode project only)

If running from an Xcode project, add these entitlements to the signing config:

- `com.apple.security.app-sandbox` — required for App Sandbox
- `com.apple.security.device.audio-input` — microphone access for recording
- `com.apple.security.network.client` — outbound network for model downloads

The entitlements file is provided at `SpeechDemo/SpeechDemo.entitlements`.

### Command-line build

```bash
cd Examples/SpeechDemo
swift build
```

Note: The command-line build produces an executable, not a sandboxed .app bundle. Microphone access requires running from Xcode with proper entitlements, or granting Terminal microphone permission in System Settings > Privacy & Security > Microphone.

## Usage

The app has three tabs:

### Dictate

1. Select an ASR engine: **Parakeet TDT** (CoreML, ~400 MB) or **Qwen3-ASR** (MLX, ~400 MB)
2. Click **Load** to download the model (first run only — cached in `~/Library/Caches/qwen3-speech/`)
3. Hold the **Record** button, speak, then release
4. The transcription appears below — click **Copy** to copy to clipboard

### Speak

1. Click **Load Qwen3-TTS** to download the model (~1 GB, first run only)
2. Type or paste text into the text field
3. Select a language from the dropdown
4. Click **Synthesize** — audio plays automatically when ready

### Echo (Voice Pipeline)

1. Click **Load Models** — downloads Silero VAD (CoreML), Smart Turn v3.2 (CoreML), Parakeet TDT (CoreML), and Qwen3-TTS (MLX)
2. Leave **Smart Turn end-of-turn detection** on (default) to have each VAD pause confirmed by the end-of-turn classifier, so a mid-sentence pause does not trigger a reply; turn it off to end turns on silence alone
3. Click **Start** to begin the voice pipeline
4. Speak into the mic — the pipeline detects speech, transcribes it, and speaks it back. With Smart Turn on, every pause logs a `[Turn]` line with the completion probability and whether the turn was ended or held
5. Wait for Echo to finish speaking before starting your next turn. You can’t interrupt a reply.
6. Click **Stop** to end the session

The Echo tab sends silence to the `SpeechCore` voice pipeline while preparing and playing each reply. This keeps the audio clock running and prevents the microphone from triggering a new turn with the speaker output. Smart Turn is attached with `VoicePipeline.setTurnCompletion(_:)`. If its download fails, the pipeline still runs and ends turns on VAD silence.

## Models downloaded on first run

| Model | Size | Cache location |
|-------|------|----------------|
| Parakeet TDT (CoreML INT8) | ~500 MB | `~/Library/Caches/qwen3-speech/aufklarer_Parakeet-TDT-v3-CoreML-INT8/` |
| Qwen3-ASR (MLX 4-bit) | ~400 MB | `~/Library/Caches/qwen3-speech/aufklarer_Qwen3-ASR-0.6B-MLX-4bit/` |
| Qwen3-TTS (MLX 4-bit) | ~1 GB | `~/Library/Caches/qwen3-speech/aufklarer_Qwen3-TTS-12Hz-0.6B-Base-MLX-4bit/` |
| Qwen3-TTS Tokenizer | ~650 MB | `~/Library/Caches/qwen3-speech/Qwen_Qwen3-TTS-Tokenizer-12Hz/` |
| Silero VAD v6.2.1 (CoreML) | ~1.2 MB | `~/Library/Caches/qwen3-speech/` |
| Smart Turn v3.2 (CoreML) | ~17 MB | `~/Library/Caches/qwen3-speech/aufklarer_Smart-Turn-v3.2-CoreML/` |
