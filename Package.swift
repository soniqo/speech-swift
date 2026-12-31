// swift-tools-version: 5.10
import PackageDescription

let package = Package(
    name: "Qwen3Speech",
    platforms: [
        .macOS("15.0"),
        .iOS("18.0")
    ],
    products: [
        .library(name: "PocketTTS", targets: ["PocketTTS"]),
        .executable(name: "pocket-tts-bench", targets: ["PocketTTSBenchmark"]),
        .library(name: "SpeechRuntime", targets: ["SpeechRuntime"]),
        .library(name: "VoxtralTTS", targets: ["VoxtralTTS"]),
        .library(name: "Qwen3ASRRuntime", targets: ["Qwen3ASRRuntime"]),
        .library(name: "GLiNER", targets: ["GLiNER"]),
        .library(name: "Clef", targets: ["Clef"]),
        .executable(name: "clef-decide", targets: ["ClefCLI"]),
        .executable(name: "gliner-bench", targets: ["GLiNERBenchmark"]),
        .library(
            name: "Qwen3ASR",
            targets: ["Qwen3ASR"]
        ),
        .library(
            name: "CohereTranscribeASR",
            targets: ["CohereTranscribeASR"]
        ),
        .library(
            name: "VoxtralASR",
            targets: ["VoxtralASR"]
        ),
        .library(
            name: "Qwen3TTS",
            targets: ["Qwen3TTS"]
        ),
        .library(
            name: "AudioCommon",
            targets: ["AudioCommon"]
        ),
        .library(
            name: "CosyVoiceTTS",
            targets: ["CosyVoiceTTS"]
        ),
        .library(
            name: "ChatterboxTTS",
            targets: ["ChatterboxTTS"]
        ),
        .library(
            name: "OmniVoiceTTS",
            targets: ["OmniVoiceTTS"]
        ),
        .library(
            name: "IndicMioTTS",
            targets: ["IndicMioTTS"]
        ),
        .library(
            name: "FishAudioTTS",
            targets: ["FishAudioTTS"]
        ),
        .library(
            name: "F5TTS",
            targets: ["F5TTS"]
        ),
        .library(name: "BreezeTTS", targets: ["BreezeTTS"]),
        .library(name: "FireRedTTS3TTS", targets: ["FireRedTTS3TTS"]),
        .library(name: "MossVoiceGeneratorTTS", targets: ["MossVoiceGeneratorTTS"]),
        .library(
            name: "HiggsTTS",
            targets: ["HiggsTTS"]
        ),
        .library(
            name: "IndexTTS2TTS",
            targets: ["IndexTTS2TTS"]
        ),
        .library(name: "KyutaiSTT", targets: ["KyutaiSTT"]),
        .library(
            name: "PersonaPlex",
            targets: ["PersonaPlex"]
        ),
        .library(
            name: "CSM",
            targets: ["CSM"]
        ),
        .library(
            name: "HibikiTranslate",
            targets: ["HibikiTranslate"]
        ),
        .library(
            name: "SpeechVAD",
            targets: ["SpeechVAD"]
        ),
        .library(
            name: "SpeechLanguageID",
            targets: ["SpeechLanguageID"]
        ),
        .library(
            name: "SpeechEnhancement",
            targets: ["SpeechEnhancement"]
        ),
        .library(
            name: "SpeechRestoration",
            targets: ["SpeechRestoration"]
        ),
        .library(
            name: "SourceSeparation",
            targets: ["SourceSeparation"]
        ),
        .library(
            name: "MusicTools",
            targets: ["MusicTools"]
        ),
        .library(
            name: "CanaryASR",
            targets: ["CanaryASR"]
        ),
        .library(
            name: "ParakeetASR",
            targets: ["ParakeetASR"]
        ),
        .library(
            name: "ParakeetStreamingASR",
            targets: ["ParakeetStreamingASR"]
        ),
        .library(
            name: "NemotronStreamingASR",
            targets: ["NemotronStreamingASR"]
        ),
        .library(
            name: "NemotronTranscribeASR",
            targets: ["NemotronTranscribeASR"]
        ),
        .library(
            name: "VoiceChat",
            targets: ["VoiceChat"]
        ),
        .library(
            name: "WhisperASR",
            targets: ["WhisperASR"]
        ),
        .library(
            name: "MossTranscribe",
            targets: ["MossTranscribe"]
        ),
        .library(
            name: "VibeVoiceTTS",
            targets: ["VibeVoiceTTS"]
        ),
        .library(
            name: "VoxCPM2TTS",
            targets: ["VoxCPM2TTS"]
        ),
        .library(
            name: "MAGNeTMusicGen",
            targets: ["MAGNeTMusicGen"]
        ),
        .library(
            name: "StableAudio3MusicGen",
            targets: ["StableAudio3MusicGen"]
        ),
        .library(
            name: "FlashSR",
            targets: ["FlashSR"]
        ),
        .library(
            name: "MagpieTTS",
            targets: ["MagpieTTS"]
        ),
        .library(
            name: "MagpieTTSCoreML",
            targets: ["MagpieTTSCoreML"]
        ),
        .library(name: "MossTTSNano", targets: ["MossTTSNano"]),
        .library(
            name: "OmnilingualASR",
            targets: ["OmnilingualASR"]
        ),
        .library(
            name: "SpeechCore",
            targets: ["SpeechCore"]
        ),
        .library(
            name: "KokoroTTS",
            targets: ["KokoroTTS"]
        ),
        .library(
            name: "SupertonicTTS",
            targets: ["SupertonicTTS"]
        ),
        .library(
            name: "Qwen3TTSCoreML",
            targets: ["Qwen3TTSCoreML"]
        ),
        .library(
            name: "Qwen3Chat",
            targets: ["Qwen3Chat"]
        ),
        .library(
            name: "FunctionGemma",
            targets: ["FunctionGemma"]
        ),
        .library(
            name: "MADLADTranslation",
            targets: ["MADLADTranslation"]
        ),
        .library(name: "RivaTranslation", targets: ["RivaTranslation"]),
        .library(
            name: "SpeechUI",
            targets: ["SpeechUI"]
        ),
        .library(
            name: "SpeechWakeWord",
            targets: ["SpeechWakeWord"]
        ),
        .library(
            name: "Audio2Face3D",
            targets: ["Audio2Face3D"]
        ),
        .executable(
            name: "speech",
            targets: ["AudioCLI"]
        ),
        .executable(
            name: "speech-server",
            targets: ["AudioServerCLI"]
        ),
        // Deprecated aliases — kept for one release cycle. Will be removed in a future version.
        .executable(
            name: "audio",
            targets: ["AudioCLI"]
        ),
        .executable(
            name: "audio-server",
            targets: ["AudioServerCLI"]
        ),
        .executable(
            name: "voicechat-bench",
            targets: ["VoiceChatBenchmark"]
        ),
        .executable(
            name: "asr-bench",
            targets: ["AsrBenchmark"]
        ),
        .executable(
            name: "vad-bench",
            targets: ["VadBenchmark"]
        ),
        .executable(
            name: "diarization-bench",
            targets: ["DiarizationBenchmark"]
        )
    ],
    dependencies: [
        .package(url: "https://github.com/ml-explore/mlx-swift", from: "0.30.0"),
        // Generic LLM runtime (loads standard HF MLX models: Qwen3, Gemma, Llama, …) — backs the
        // larger on-device chat model. The MLXLLM/MLXLMCommon libraries moved here from
        // mlx-swift-examples. Pins mlx-swift .upToNextMinor(0.32.3), compatible with ours.
        // Pin the stable release matched to MLX Swift 0.32.3. Tracking the upstream
        // main branch made clean release and Homebrew builds non-reproducible.
        .package(url: "https://github.com/ml-explore/mlx-swift-lm", exact: "3.32.3"),
        .package(url: "https://github.com/apple/swift-argument-parser", from: "1.5.0"),
        .package(url: "https://github.com/modelcontextprotocol/swift-sdk.git", exact: "0.12.1"),
        .package(url: "https://github.com/apple/swift-system.git", from: "1.8.0"),
        .package(url: "https://github.com/huggingface/swift-transformers", from: "1.1.6"),
        .package(url: "https://github.com/hummingbird-project/hummingbird.git", "2.5.0"..<"2.17.0"),
        .package(url: "https://github.com/hummingbird-project/hummingbird-websocket.git", "2.6.0"..<"2.7.0"),
        // Pin swift-websocket to 1.5.x — 1.6.0 added `import NIOSSL` in WSCore/WebSocketHandler.swift
        // without declaring swift-nio-ssl as a target dependency, so the module is unresolvable
        // on a clean checkout. https://github.com/hummingbird-project/swift-websocket
        .package(url: "https://github.com/hummingbird-project/swift-websocket.git", "1.5.0"..<"1.6.0"),
        // WhisperKit (Argmax) — retained for benchmark comparison against the native WhisperASR runtime.
        .package(url: "https://github.com/argmaxinc/WhisperKit", from: "1.0.0"),
        // Grammar-constrained decoding for chat response formats. The same engine and release
        // Ollama's MLX runner applies to structured outputs; exact so a grammar change is a
        // deliberate bump.
        .package(url: "https://github.com/mlc-ai/xgrammar", exact: "0.2.7")
    ],
    targets: [
        .target(name: "PocketTTS", dependencies: ["AudioCommon", "SpeechRuntime"],
                exclude: ["THIRD_PARTY_NOTICES.md", "Apache-2.0.txt"]),
        .testTarget(
            name: "MLXCommonTests",
            dependencies: [
                "MLXCommon", "AudioCommon", "SpeechVAD", "OmniVoiceTTS", "GLiNER",
                .product(name: "MLX", package: "mlx-swift"),
                .product(name: "MLXRandom", package: "mlx-swift")
            ]
        ),
        .testTarget(name: "PocketTTSTests", dependencies: ["PocketTTS", "AudioCommon"], resources: [.process("Resources")]),
        .executableTarget(name: "PocketTTSBenchmark", dependencies: ["PocketTTS", "KokoroTTS", "AudioCommon"]),
        .target(name: "SpeechRuntime"),
        .target(name: "Qwen3ASRRuntime", dependencies: ["SpeechRuntime", "Qwen3ASR", "AudioCommon"]),
        .testTarget(name: "SpeechRuntimeTests", dependencies: ["SpeechRuntime"]),
        .testTarget(name: "Qwen3ASRRuntimeTests", dependencies: ["Qwen3ASRRuntime", "Qwen3ASR", "AudioCommon"]),
        .target(
            name: "AudioCommon",
            dependencies: [
                .product(name: "Hub", package: "swift-transformers")
            ]
        ),
        .target(
            name: "MLXCommon",
            dependencies: [
                "AudioCommon",
                .product(name: "MLX", package: "mlx-swift"),
                .product(name: "MLXNN", package: "mlx-swift"),
                .product(name: "MLXFast", package: "mlx-swift"),
                .product(name: "MLXFFT", package: "mlx-swift"),
            ]
        ),
        .target(
            name: "Qwen3ASR",
            dependencies: [
                "AudioCommon",
                "MLXCommon",
                "SpeechVAD",
                .product(name: "Tokenizers", package: "swift-transformers"),
                .product(name: "MLX", package: "mlx-swift"),
                .product(name: "MLXNN", package: "mlx-swift"),
                .product(name: "MLXFast", package: "mlx-swift")
            ]
        ),
        .target(
            name: "VoiceChat",
            dependencies: [
                "AudioCommon",
                "MLXCommon",
                .product(name: "Hub", package: "swift-transformers"),
                .product(name: "MLX", package: "mlx-swift"),
                .product(name: "MLXNN", package: "mlx-swift"),
                .product(name: "MLXFast", package: "mlx-swift"),
                .product(name: "MLXFFT", package: "mlx-swift"),
                .product(name: "MLXRandom", package: "mlx-swift"),
                .product(name: "MLXLLM", package: "mlx-swift-lm"),
                .product(name: "MLXLMCommon", package: "mlx-swift-lm"),
                .product(name: "Tokenizers", package: "swift-transformers"),
            ],
            resources: [.process("Resources")]
        ),
        .executableTarget(
            name: "VoiceChatBenchmark",
            dependencies: [
                "AudioCommon",
                "VoiceChat",
                .product(name: "MLX", package: "mlx-swift"),
                .product(name: "MLXNN", package: "mlx-swift"),
                .product(name: "MLXRandom", package: "mlx-swift"),
                .product(name: "ArgumentParser", package: "swift-argument-parser"),
            ]
        ),
        .target(
            name: "CohereTranscribeASR",
            dependencies: [
                "MLXCommon",
                "AudioCommon",
                .product(name: "MLX", package: "mlx-swift"),
                .product(name: "MLXNN", package: "mlx-swift"),
                .product(name: "MLXFast", package: "mlx-swift"),
                .product(name: "MLXFFT", package: "mlx-swift"),
                .product(name: "Tokenizers", package: "swift-transformers"),
            ]
        ),
        .target(
            name: "VoxtralASR",
            dependencies: [
                "AudioCommon",
                "MLXCommon",
                .product(name: "MLX", package: "mlx-swift"),
                .product(name: "MLXNN", package: "mlx-swift"),
                .product(name: "MLXFast", package: "mlx-swift"),
                .product(name: "MLXFFT", package: "mlx-swift"),
            ]
        ),
        .target(
            name: "Qwen3TTS",
            dependencies: [
                "AudioCommon",
                "MLXCommon",
                .product(name: "MLX", package: "mlx-swift"),
                .product(name: "MLXNN", package: "mlx-swift"),
                .product(name: "MLXFast", package: "mlx-swift")
            ]
        ),
        .target(
            name: "Qwen3TTSCoreML",
            dependencies: [
                "AudioCommon",
            ]
        ),
        .target(
            name: "CosyVoiceTTS",
            dependencies: [
                "AudioCommon",
                "MLXCommon",
                .product(name: "MLX", package: "mlx-swift"),
                .product(name: "MLXNN", package: "mlx-swift"),
                .product(name: "MLXFast", package: "mlx-swift")
            ]
        ),
        .target(
            name: "OmniVoiceTTS",
            dependencies: [
                "AudioCommon",
                "MLXCommon",
                .product(name: "MLX", package: "mlx-swift"),
                .product(name: "MLXNN", package: "mlx-swift"),
                .product(name: "MLXFast", package: "mlx-swift"),
                .product(name: "MLXFFT", package: "mlx-swift"),
                .product(name: "Hub", package: "swift-transformers"),
                .product(name: "Tokenizers", package: "swift-transformers")
            ]
        ),
        .target(
            name: "ChatterboxTTS",
            dependencies: [
                "AudioCommon",
                "MLXCommon",
                .product(name: "MLX", package: "mlx-swift"),
                .product(name: "MLXNN", package: "mlx-swift"),
                .product(name: "MLXFast", package: "mlx-swift"),
                .product(name: "Hub", package: "swift-transformers"),
                .product(name: "Tokenizers", package: "swift-transformers")
            ]
        ),
        .target(
            name: "IndicMioTTS",
            dependencies: [
                "AudioCommon",
                "MLXCommon",
                .product(name: "MLX", package: "mlx-swift"),
                .product(name: "MLXNN", package: "mlx-swift"),
                .product(name: "MLXFast", package: "mlx-swift"),
                .product(name: "MLXFFT", package: "mlx-swift"),
                .product(name: "Hub", package: "swift-transformers"),
                .product(name: "Tokenizers", package: "swift-transformers")
            ]
        ),
        .target(
            name: "FishAudioTTS",
            dependencies: [
                "AudioCommon",
                "MLXCommon",
                "SpeechRuntime",
                .product(name: "MLXLMCommon", package: "mlx-swift-lm"),
                .product(name: "MLX", package: "mlx-swift"),
                .product(name: "MLXNN", package: "mlx-swift"),
                .product(name: "MLXFast", package: "mlx-swift"),
                .product(name: "Hub", package: "swift-transformers"),
                .product(name: "Tokenizers", package: "swift-transformers")
            ]
        ),
        .target(
            name: "F5TTS",
            dependencies: [
                "AudioCommon",
                "MLXCommon",
                .product(name: "MLX", package: "mlx-swift"),
                .product(name: "MLXNN", package: "mlx-swift"),
                .product(name: "MLXFast", package: "mlx-swift"),
                .product(name: "MLXFFT", package: "mlx-swift"),
            ]
        ),
        .target(
            name: "BreezeTTS",
            dependencies: [
                "AudioCommon", "MLXCommon", "Qwen3TTS",
                .product(name: "Hub", package: "swift-transformers"),
                .product(name: "MLX", package: "mlx-swift"),
                .product(name: "MLXNN", package: "mlx-swift"),
                .product(name: "MLXFast", package: "mlx-swift"),
                .product(name: "Tokenizers", package: "swift-transformers"),
            ]
        ),
        .target(
            name: "FireRedTTS3TTS",
            dependencies: [
                "AudioCommon", "MLXCommon",
                .product(name: "MLX", package: "mlx-swift"),
                .product(name: "MLXNN", package: "mlx-swift"),
                .product(name: "MLXFast", package: "mlx-swift"),
                .product(name: "MLXFFT", package: "mlx-swift"),
                .product(name: "Tokenizers", package: "swift-transformers"),
            ]
        ),
        .testTarget(
            name: "FireRedTTS3TTSTests",
            dependencies: ["FireRedTTS3TTS", "AudioCommon", .product(name: "MLX", package: "mlx-swift")],
            resources: [.copy("Resources")]
        ),
        .target(
            name: "MossVoiceGeneratorTTS",
            dependencies: [
                "AudioCommon", "MLXCommon",
                .product(name: "MLX", package: "mlx-swift"),
                .product(name: "MLXNN", package: "mlx-swift"),
                .product(name: "MLXFast", package: "mlx-swift"),
                .product(name: "Hub", package: "swift-transformers"),
                .product(name: "Tokenizers", package: "swift-transformers"),
            ]
        ),
        .testTarget(
            name: "MossVoiceGeneratorTTSTests",
            dependencies: ["MossVoiceGeneratorTTS", "Qwen3TTS", "AudioCommon", "MLXCommon", .product(name: "MLX", package: "mlx-swift")],
            resources: [.copy("Fixtures")]
        ),
        .target(
            name: "HiggsTTS",
            dependencies: [
                "AudioCommon",
                "MLXCommon",
                .product(name: "MLX", package: "mlx-swift"),
                .product(name: "MLXNN", package: "mlx-swift"),
                .product(name: "MLXFast", package: "mlx-swift"),
                .product(name: "Hub", package: "swift-transformers"),
                .product(name: "Tokenizers", package: "swift-transformers"),
            ]
        ),
        .target(
            name: "VoxtralTTS",
            dependencies: [
                "AudioCommon", "MLXCommon", "SpeechRuntime",
                .product(name: "MLX", package: "mlx-swift"),
                .product(name: "MLXNN", package: "mlx-swift"),
                .product(name: "MLXFast", package: "mlx-swift"),
                .product(name: "MLXRandom", package: "mlx-swift"),
            ],
            resources: [.copy("LICENSE-reference")]
        ),
        .testTarget(name: "VoxtralTTSTests", dependencies: ["VoxtralTTS", "Qwen3ASR", "AudioCommon"],
                    resources: [.copy("Resources")]),
        .target(
            name: "IndexTTS2TTS",
            dependencies: [
                "AudioCommon",
                "ChatterboxTTS",
                "MLXCommon",
                "SpeechRestoration",
                .product(name: "MLX", package: "mlx-swift"),
            ]
        ),
        .target(
            name: "KyutaiSTT",
            dependencies: [
                "MLXCommon",
                "AudioCommon", "PersonaPlex",
                .product(name: "MLX", package: "mlx-swift"),
                .product(name: "MLXNN", package: "mlx-swift"),
            ]
        ),
        .target(
            name: "PersonaPlex",
            dependencies: [
                "AudioCommon",
                "MLXCommon",
                .product(name: "MLX", package: "mlx-swift"),
                .product(name: "MLXNN", package: "mlx-swift"),
                .product(name: "MLXFast", package: "mlx-swift")
            ]
        ),
        .target(
            name: "CSM",
            dependencies: [
                "AudioCommon",
                "MLXCommon",
                "PersonaPlex",
                .product(name: "MLX", package: "mlx-swift"),
                .product(name: "MLXNN", package: "mlx-swift"),
                .product(name: "MLXFast", package: "mlx-swift"),
                .product(name: "MLXRandom", package: "mlx-swift"),
                .product(name: "Tokenizers", package: "swift-transformers"),
                .product(name: "Hub", package: "swift-transformers")
            ]
        ),
        .target(
            name: "HibikiTranslate",
            dependencies: [
                "AudioCommon",
                "MLXCommon",
                "PersonaPlex",
                .product(name: "MLX", package: "mlx-swift"),
                .product(name: "MLXNN", package: "mlx-swift"),
                .product(name: "MLXFast", package: "mlx-swift"),
                .product(name: "MLXRandom", package: "mlx-swift")
            ]
        ),
        .target(
            name: "SpeechVAD",
            dependencies: [
                "AudioCommon",
                "MLXCommon",
                .product(name: "MLX", package: "mlx-swift"),
                .product(name: "MLXNN", package: "mlx-swift"),
            ]
        ),
        .target(
            name: "SpeechLanguageID",
            dependencies: [
                "AudioCommon",
                "MLXCommon",
                .product(name: "MLX", package: "mlx-swift"),
                .product(name: "MLXNN", package: "mlx-swift"),
            ]
        ),
        .target(
            name: "LocalVQEAECFrontend",
            path: "Sources/LocalVQEAECFrontend",
            publicHeadersPath: "include",
            cxxSettings: [
                .headerSearchPath("include"),
            ]
        ),
        .target(
            name: "SpeechEnhancement",
            dependencies: [
                "AudioCommon",
                "MLXCommon",
                "LocalVQEAECFrontend",
                .product(name: "MLX", package: "mlx-swift"),
                .product(name: "MLXNN", package: "mlx-swift"),
            ]
        ),
        .target(
            name: "SpeechRestoration",
            dependencies: [
                "AudioCommon",
            ]
        ),
        .target(
            name: "SourceSeparation",
            dependencies: [
                "AudioCommon",
                "MLXCommon",
                .product(name: "MLX", package: "mlx-swift"),
                .product(name: "MLXNN", package: "mlx-swift"),
                .product(name: "MLXFast", package: "mlx-swift"),
            ]
        ),
        .target(
            name: "MusicTools"
        ),
        .target(
            name: "CanaryASR",
            dependencies: [
                "AudioCommon",
            ]
        ),
        .target(
            name: "ParakeetASR",
            dependencies: [
                "AudioCommon",
            ]
        ),
        .target(
            name: "ParakeetStreamingASR",
            dependencies: [
                "AudioCommon",
            ]
        ),
        .target(
            name: "NemotronStreamingASR",
            dependencies: [
                "AudioCommon",
                "MLXCommon",
                .product(name: "MLX", package: "mlx-swift"),
                .product(name: "MLXNN", package: "mlx-swift"),
                .product(name: "MLXFast", package: "mlx-swift"),
            ]
        ),
        .target(
            name: "NemotronTranscribeASR",
            dependencies: [
                "AudioCommon",
                "MLXCommon",
                "SpeechVAD",
                "VoiceChat",
                .product(name: "MLX", package: "mlx-swift"),
                .product(name: "MLXNN", package: "mlx-swift"),
                .product(name: "MLXFast", package: "mlx-swift"),
                .product(name: "MLXFFT", package: "mlx-swift"),
                .product(name: "MLXLLM", package: "mlx-swift-lm"),
                .product(name: "MLXLMCommon", package: "mlx-swift-lm"),
                .product(name: "Tokenizers", package: "swift-transformers"),
            ]
        ),
        .target(
            name: "VibeVoiceTTS",
            dependencies: [
                "AudioCommon",
                "MLXCommon",
                .product(name: "MLX", package: "mlx-swift"),
                .product(name: "MLXNN", package: "mlx-swift"),
                .product(name: "MLXFast", package: "mlx-swift"),
                .product(name: "MLXRandom", package: "mlx-swift"),
                .product(name: "Transformers", package: "swift-transformers")
            ]
        ),
        .target(
            name: "VoxCPM2TTS",
            dependencies: [
                "AudioCommon",
                "MLXCommon",
                .product(name: "MLX", package: "mlx-swift"),
                .product(name: "MLXNN", package: "mlx-swift"),
                .product(name: "MLXFast", package: "mlx-swift"),
                .product(name: "MLXRandom", package: "mlx-swift"),
                .product(name: "Transformers", package: "swift-transformers")
            ]
        ),
        .target(
            name: "MAGNeTMusicGen",
            dependencies: [
                "AudioCommon",
                "MLXCommon",
                .product(name: "MLX", package: "mlx-swift"),
                .product(name: "MLXNN", package: "mlx-swift"),
                .product(name: "MLXFast", package: "mlx-swift"),
                .product(name: "MLXRandom", package: "mlx-swift"),
                .product(name: "Transformers", package: "swift-transformers")
            ]
        ),
        .target(
            name: "StableAudio3MusicGen",
            dependencies: [
                "AudioCommon",
                "MLXCommon",
                .product(name: "MLX", package: "mlx-swift"),
                .product(name: "MLXNN", package: "mlx-swift"),
                .product(name: "MLXFast", package: "mlx-swift"),
                .product(name: "MLXRandom", package: "mlx-swift"),
            ]
        ),
        .target(
            name: "FlashSR",
            dependencies: [
                "AudioCommon",
                "MLXCommon",
                .product(name: "MLX", package: "mlx-swift"),
                .product(name: "MLXNN", package: "mlx-swift"),
                .product(name: "MLXFast", package: "mlx-swift"),
                .product(name: "MLXRandom", package: "mlx-swift"),
            ]
        ),
        .target(
            name: "MagpieTTS",
            dependencies: [
                "AudioCommon",
                "MLXCommon",
                .product(name: "MLX", package: "mlx-swift"),
                .product(name: "MLXNN", package: "mlx-swift"),
                .product(name: "MLXFast", package: "mlx-swift"),
                .product(name: "MLXRandom", package: "mlx-swift"),
            ],
            resources: [
                .process("Resources"),
            ]
        ),
        .target(
            name: "MagpieTTSCoreML",
            dependencies: [
                "AudioCommon",
                "MagpieTTS",
                .product(name: "MLX", package: "mlx-swift"),
                .product(name: "MLXRandom", package: "mlx-swift"),
            ]
        ),
        .target(name: "MossTTSNano", dependencies: ["AudioCommon"]),
        .target(
            name: "OmnilingualASR",
            dependencies: [
                "AudioCommon",
                "MLXCommon",
                .product(name: "MLX", package: "mlx-swift"),
                .product(name: "MLXNN", package: "mlx-swift"),
                .product(name: "MLXFast", package: "mlx-swift")
            ]
        ),
        .binaryTarget(
            name: "CSpeechCore",
            url: "https://github.com/soniqo/speech-core/releases/download/v0.0.14/SpeechCore.xcframework.zip",
            checksum: "68517f044b98a54e8779dccab850ae383ad5a5595471430c9e10118abec345cd"
        ),
        .target(
            name: "SpeechCore",
            dependencies: [
                "CSpeechCore",
                "AudioCommon",
            ]
        ),
        .target(
            name: "KokoroTTS",
            dependencies: [
                "AudioCommon",
            ],
            resources: [
                .process("Resources"),
            ]
        ),
        .target(
            name: "SupertonicTTS",
            dependencies: [
                "AudioCommon",
            ]
        ),
        // C surface over XGrammar's C++ API, so Qwen3Chat (and everything importing it) stays
        // free of Swift/C++ interoperability.
        .target(
            name: "CXGrammarBridge",
            dependencies: [
                .product(name: "XGrammar", package: "xgrammar"),
            ],
            exclude: ["vendor/dlpack/LICENSE"],
            cxxSettings: [
                // dlpack.h, vendored from XGrammar's own 3rdparty copy (Apache-2.0): XGrammar's
                // public matcher header includes it but keeps its search path private.
                .headerSearchPath("vendor"),
                .define("XGRAMMAR_ENABLE_LOG_DEBUG", to: "0"),
                .define("XGRAMMAR_ENABLE_CPPTRACE", to: "0"),
            ]
        ),
        .target(
            name: "Qwen3Chat",
            dependencies: [
                "AudioCommon",
                "MLXCommon",
                "CXGrammarBridge",
                .product(name: "Hub", package: "swift-transformers"),
                .product(name: "Tokenizers", package: "swift-transformers"),
                .product(name: "MLXLLM", package: "mlx-swift-lm"),
                .product(name: "MLX", package: "mlx-swift"),
                .product(name: "MLXNN", package: "mlx-swift"),
                .product(name: "MLXFast", package: "mlx-swift"),
                .product(name: "MLXLMCommon", package: "mlx-swift-lm"),
            ]
        ),
        .target(name: "Clef", dependencies: ["Qwen3Chat", "MLXCommon", "AudioCommon",
            .product(name: "MLX", package: "mlx-swift"),
            .product(name: "MLXNN", package: "mlx-swift"),
            .product(name: "MLXFast", package: "mlx-swift"),
            .product(name: "Hub", package: "swift-transformers"),
            .product(name: "Tokenizers", package: "swift-transformers")], resources: [.copy("LICENSE-reference")]),
        .executableTarget(name: "ClefCLI", dependencies: ["Clef"]),
        .testTarget(name: "ClefTests", dependencies: ["Clef", "Qwen3Chat",
            .product(name: "MLXNN", package: "mlx-swift"),
            .product(name: "MLX", package: "mlx-swift")], resources: [.copy("Fixtures")]),
        .target(name: "GLiNER", dependencies: [
            "MLXCommon",
            "AudioCommon",
            .product(name: "Hub", package: "swift-transformers"),
            .product(name: "MLX", package: "mlx-swift"),
            .product(name: "MLXNN", package: "mlx-swift"),
            .product(name: "Tokenizers", package: "swift-transformers"),
        ], resources: [.copy("LICENSE-reference")]),
        .executableTarget(name: "GLiNERBenchmark", dependencies: ["GLiNER", .product(name: "MLX", package: "mlx-swift")]),
        .testTarget(name: "GLiNERTests", dependencies: ["GLiNER", "GLiNERBenchmark", .product(name: "MLX", package: "mlx-swift"), .product(name: "MLXNN", package: "mlx-swift")]),
        .target(
            name: "FunctionGemma",
            dependencies: [
                "AudioCommon",
                .product(name: "Hub", package: "swift-transformers"),
                .product(name: "Tokenizers", package: "swift-transformers"),
            ]
        ),
        .target(
            name: "MADLADTranslation",
            dependencies: [
                "AudioCommon",
                "MLXCommon",
                .product(name: "MLX", package: "mlx-swift"),
                .product(name: "MLXNN", package: "mlx-swift"),
                .product(name: "MLXFast", package: "mlx-swift"),
                .product(name: "Transformers", package: "swift-transformers"),
            ]
        ),
        .target(
            name: "RivaTranslation",
            dependencies: [
                "AudioCommon",
                "MLXCommon",
                "SpeechRuntime",
                .product(name: "MLX", package: "mlx-swift"),
                .product(name: "MLXLLM", package: "mlx-swift-lm"),
                .product(name: "MLXLMCommon", package: "mlx-swift-lm"),
                .product(name: "Tokenizers", package: "swift-transformers"),
            ]
        ),
        .target(
            name: "SpeechUI",
            dependencies: []
        ),
        .target(
            name: "SpeechWakeWord",
            dependencies: ["AudioCommon"]
        ),
        .target(
            name: "WhisperASR",
            dependencies: [
                "AudioCommon"
            ]
        ),
        .target(
            name: "MossTranscribe",
            dependencies: [
                "AudioCommon",
                "MLXCommon",
                .product(name: "MLX", package: "mlx-swift"),
                .product(name: "MLXNN", package: "mlx-swift"),
                .product(name: "MLXFast", package: "mlx-swift"),
                .product(name: "MLXLMCommon", package: "mlx-swift-lm"),
                .product(name: "Tokenizers", package: "swift-transformers")
            ]
        ),
        .target(
            name: "Audio2Face3D",
            dependencies: [
                "MLXCommon",
                "AudioCommon",
                .product(name: "MLX", package: "mlx-swift")
            ]
        ),
        .target(
            name: "AudioCLILib",
            dependencies: [
                "MLXCommon",
                "FishAudioTTS",
                "PocketTTS",
                "VoxtralTTS",
                "SpeechRuntime",
                "Qwen3ASRRuntime",
                "CohereTranscribeASR",
                "KyutaiSTT",
                "Qwen3ASR",
                "Qwen3TTS",
                "CosyVoiceTTS",
                "Qwen3TTSCoreML",
                "PersonaPlex",
                "CSM",
                "HibikiTranslate",
                "SpeechVAD",
                "SpeechLanguageID",
                "SpeechEnhancement",
                "SpeechRestoration",
                "SourceSeparation",
                "MusicTools",
                "ParakeetASR",
                "ParakeetStreamingASR",
                "NemotronStreamingASR",
                "NemotronTranscribeASR",
                "WhisperASR",
                "MossTranscribe",
                "VoiceChat",
                "OmnilingualASR",
                "VoxtralASR",
                "KokoroTTS",
                "VibeVoiceTTS",
                "VoxCPM2TTS",
                "F5TTS",
                "HiggsTTS",
                "BreezeTTS",
                "FireRedTTS3TTS",
                "MossVoiceGeneratorTTS",
                "IndexTTS2TTS",
                "IndicMioTTS",
                "MAGNeTMusicGen",
                "StableAudio3MusicGen",
                "FlashSR",
                "MagpieTTS",
                "MagpieTTSCoreML",
                "MADLADTranslation",
                "MossTTSNano",
                "GLiNER",
                "Clef",
                "SpeechWakeWord",
                "Audio2Face3D",
                "AudioCommon",
                .product(name: "MLX", package: "mlx-swift"),
                .product(name: "MLXRandom", package: "mlx-swift"),
                .product(name: "ArgumentParser", package: "swift-argument-parser"),
                .product(name: "MCP", package: "swift-sdk"),
                .product(name: "SystemPackage", package: "swift-system")
            ]
        ),
        .executableTarget(
            name: "AudioCLI",
            dependencies: ["AudioCLILib"]
        ),
        .executableTarget(
            name: "AsrBenchmark",
            dependencies: [
                "AudioCommon",
                "KyutaiSTT",
                "CohereTranscribeASR",
                "Qwen3ASR",
                "ParakeetASR",
                "NemotronStreamingASR",
                "OmnilingualASR",
                "WhisperASR",
                "VoxtralASR",
                "MossTranscribe",
                .product(name: "MLX", package: "mlx-swift"),
                .product(name: "WhisperKit", package: "WhisperKit"),
                .product(name: "ArgumentParser", package: "swift-argument-parser")
            ]
        ),
        .target(
            name: "BenchmarkSupport",
            dependencies: [
                "AudioCommon",
                "SpeechVAD",
            ]
        ),
        .executableTarget(
            name: "VadBenchmark",
            dependencies: [
                "AudioCommon",
                "SpeechVAD",
                "BenchmarkSupport",
                .product(name: "ArgumentParser", package: "swift-argument-parser")
            ]
        ),
        .executableTarget(
            name: "DiarizationBenchmark",
            dependencies: [
                "AudioCommon",
                "MossTranscribe",
                "SpeechVAD",
                "BenchmarkSupport",
                .product(name: "ArgumentParser", package: "swift-argument-parser")
            ]
        ),
        .target(
            name: "AudioServer",
            dependencies: [
                "Qwen3Chat",
                "WhisperASR",
                .product(name: "MLX", package: "mlx-swift"),
                "PocketTTS",
                "VoxtralTTS",
                "SpeechRuntime",
                "Qwen3ASRRuntime",
                "Qwen3ASR",
                "Qwen3TTS",
                "Qwen3TTSCoreML",
                "CosyVoiceTTS",
                "ParakeetASR",
                "ParakeetStreamingASR",
                "NemotronStreamingASR",
                "OmnilingualASR",
                "KokoroTTS",
                "VoxCPM2TTS",
                "IndicMioTTS",
                "MagpieTTS",
                "MagpieTTSCoreML",
                "VibeVoiceTTS",
                "PersonaPlex",
                "HibikiTranslate",
                "SpeechEnhancement",
                "SpeechVAD",
                "SourceSeparation",
                "FlashSR",
                "MAGNeTMusicGen",
                "StableAudio3MusicGen",
                "AudioCommon",
                .product(name: "Hummingbird", package: "hummingbird"),
                .product(name: "HummingbirdWebSocket", package: "hummingbird-websocket"),
                // Pulled in via hummingbird-websocket but we keep the explicit
                // pin (see top-level deps) so 1.6.0+ can't slip in; reference
                // it here so SwiftPM doesn't warn that the pin is unused.
                .product(name: "WSCore", package: "swift-websocket")
            ]
        ),
        .executableTarget(
            name: "AudioServerCLI",
            dependencies: [
                "AudioServer",
                .product(name: "ArgumentParser", package: "swift-argument-parser")
            ]
        ),
        .testTarget(
            name: "CSMTests",
            dependencies: [
                "CSM", "PersonaPlex",
                .product(name: "MLX", package: "mlx-swift"),
            ]
        ),
        .testTarget(
            name: "BenchmarkSupportTests",
            dependencies: ["BenchmarkSupport", "AudioCommon", "SpeechVAD"]
        ),
        .testTarget(
            name: "DiarizationBenchmarkTests",
            dependencies: ["DiarizationBenchmark", "BenchmarkSupport"]
        ),
        .testTarget(
            name: "PersonaPlexTests",
            dependencies: ["PersonaPlex", "AudioCommon", "Qwen3ASR"],
            resources: [
                .copy("Resources/test_audio.wav")
            ]
        ),
        .testTarget(
            name: "HibikiTranslateTests",
            dependencies: ["HibikiTranslate", "AudioCommon", "ParakeetASR", "Qwen3TTS", "MADLADTranslation"],
            resources: [
                .copy("Resources/fleurs_fr.wav"),
                .copy("Resources/hibiki_official_es_5s.wav"),
                .copy("Resources/fleurs_pt.wav"),
                .copy("Resources/fleurs_de.wav"),
            ]
        ),
        .testTarget(
            name: "Qwen3ASRTests",
            dependencies: [
                "Qwen3ASR",
                "SpeechVAD",
                "AudioCommon",
                "MLXCommon",
                // PreQuantizedLinearTests imports MLXRandom.
                .product(name: "MLXRandom", package: "mlx-swift"),
            ],
            resources: [
                .copy("Resources/test_audio.wav"),
                .copy("Resources/kokoro_continuous_stitched.wav"),
            ]
        ),
        .testTarget(
            name: "VoiceChatTests",
            dependencies: [
                "VoiceChat",
                .product(name: "MLX", package: "mlx-swift"),
                .product(name: "MLXNN", package: "mlx-swift"),
                .product(name: "MLXLMCommon", package: "mlx-swift-lm"),
            ],
            resources: [.process("Resources")]
        ),
        .testTarget(
            name: "VoiceChatBenchmarkTests",
            dependencies: ["VoiceChatBenchmark"]
        ),
        .testTarget(
            name: "KyutaiSTTTests",
            dependencies: ["KyutaiSTT", "AudioCommon", "PersonaPlex", "KokoroTTS"]
        ),
        .testTarget(
            name: "AsrBenchmarkTests",
            dependencies: ["AsrBenchmark"]
        ),
        .testTarget(
            name: "CohereTranscribeASRTests",
            dependencies: ["CohereTranscribeASR", "AudioCommon"]
        ),
        .testTarget(
            name: "VoxtralASRTests",
            dependencies: ["VoxtralASR", "AudioCommon"]
        ),
        .testTarget(
            name: "WhisperASRTests",
            dependencies: ["WhisperASR"]
        ),
        .testTarget(
            name: "MossTranscribeTests",
            dependencies: [
                "MossTranscribe",
                "AudioCommon",
                "MLXCommon",
                .product(name: "MLX", package: "mlx-swift"),
                .product(name: "Tokenizers", package: "swift-transformers")
            ]
        ),
        .testTarget(
            name: "Qwen3TTSTests",
            dependencies: ["Qwen3TTS", "Qwen3ASR", "AudioCommon"]
        ),
        .testTarget(
            name: "Qwen3TTSCoreMLTests",
            dependencies: ["Qwen3TTSCoreML", "Qwen3ASR", "AudioCommon"]
        ),
        .testTarget(
            name: "CosyVoiceTTSTests",
            dependencies: ["CosyVoiceTTS", "AudioCommon"]
        ),
        .testTarget(
            name: "OmniVoiceTTSTests",
            dependencies: [
                "OmniVoiceTTS", "AudioCommon", "MLXCommon",
                .product(name: "MLX", package: "mlx-swift")
            ]
        ),
        .testTarget(
            name: "ChatterboxTTSTests",
            dependencies: [
                "ChatterboxTTS", "AudioCommon", "MLXCommon",
                .product(name: "MLX", package: "mlx-swift")
            ]
        ),
        .testTarget(
            name: "IndicMioTTSTests",
            dependencies: [
                "IndicMioTTS", "AudioCommon", "MLXCommon", "Qwen3ASR",
                .product(name: "MLX", package: "mlx-swift")
            ]
        ),
        .testTarget(
            name: "FishAudioTTSTests",
            dependencies: [
                "FishAudioTTS", "AudioCommon", "MLXCommon", "Qwen3ASR",
                .product(name: "MLX", package: "mlx-swift")
            ],
            resources: [.copy("Resources")]
        ),
        .testTarget(
            name: "F5TTSTests",
            dependencies: [
                "F5TTS", "AudioCommon", "MLXCommon", "Qwen3ASR",
                .product(name: "MLX", package: "mlx-swift")
            ],
            resources: [
                .copy("Resources/pinyin_fixtures.json"),
                .copy("Resources/pinyin_lexicon_subset.tsv"),
            ]
        ),
        .testTarget(
            name: "BreezeTTSTests",
            dependencies: ["BreezeTTS", "Qwen3ASR", "AudioCommon"],
            resources: [.copy("Resources")]
        ),
        .testTarget(
            name: "HiggsTTSTests",
            dependencies: [
                "HiggsTTS", "AudioCommon", "Qwen3ASR",
                .product(name: "MLX", package: "mlx-swift")
            ]
        ),
        .testTarget(
            name: "IndexTTS2TTSTests",
            dependencies: [
                "IndexTTS2TTS",
                "AudioCommon",
                "Qwen3ASR",
            ]
        ),
        .testTarget(
            name: "SpeechVADTests",
            dependencies: [
                "SpeechVAD",
                "AudioCommon",
                .product(name: "MLX", package: "mlx-swift"),
            ]
        ),
        .testTarget(
            name: "SpeechLanguageIDTests",
            dependencies: [
                "SpeechLanguageID",
                "AudioCommon",
                .product(name: "MLX", package: "mlx-swift"),
            ]
        ),
        .testTarget(
            name: "CanaryASRTests",
            dependencies: ["CanaryASR", "AudioCommon"],
            resources: [
                .copy("Resources/test_audio.wav"),
                .copy("Resources/nemo_mel_reference.json")
            ]
        ),
        .testTarget(
            name: "ParakeetASRTests",
            dependencies: ["ParakeetASR", "AudioCommon"],
            resources: [
                .copy("Resources/test_audio.wav"),
                .copy("Resources/test_audio_german.wav"),
                .copy("Resources/tdt_duration_zero.wav"),
                .copy("Resources/tdt_duration_zero.txt"),
                .copy("Resources/quiet_window_calibration.wav"),
                .copy("Resources/quiet_window_calibration.txt"),
                .copy("Resources/legacy_mel_reference.json"),
                .copy("Resources/context_french.wav"),
                .copy("Resources/context_english.wav"),
                .copy("Resources/context_phase.wav"),
                .copy("Resources/context_regressions.txt"),
                .copy("Resources/context_empty_window.wav"),
                .copy("Resources/join_earlier_anchor.wav"),
                .copy("Resources/join_late_anchor.wav"),
                .copy("Resources/join_french_continuation.wav"),
                .copy("Resources/join_regressions.txt"),
                .copy("Resources/nemo_mel_reference.json"),
                .copy("Resources/nemo_mel_reference_quiet.json")
            ]
        ),
        .testTarget(
            name: "ParakeetStreamingASRTests",
            dependencies: ["ParakeetStreamingASR", "AudioCommon"],
            resources: [
                .copy("Resources/test_audio.wav")
            ]
        ),
        .testTarget(
            name: "NemotronStreamingASRTests",
            dependencies: ["NemotronStreamingASR", "AudioCommon", "KokoroTTS"],
            resources: [
                .copy("Resources/test_audio.wav"),
                .copy("Resources/overlapped_speech.wav"),
                .copy("Resources/english.json"),
            ]
        ),
        .testTarget(
            name: "NemotronTranscribeASRTests",
            dependencies: [
                "NemotronTranscribeASR",
                "AudioCommon",
                .product(name: "MLX", package: "mlx-swift"),
            ]
        ),
        .testTarget(
            name: "OmnilingualASRTests",
            dependencies: ["OmnilingualASR", "AudioCommon"],
            resources: [
                .copy("Resources/test_audio.wav"),
                .copy("Resources/fleurs_en.wav"),
                .copy("Resources/fleurs_hi.wav"),
                .copy("Resources/fleurs_fr.wav"),
                .copy("Resources/fleurs_ar.wav")
            ]
        ),
        .testTarget(
            name: "AudioCommonTests",
            dependencies: [
                "AudioCommon",
            ]
        ),
        .testTarget(
            name: "KokoroTTSTests",
            dependencies: [
                "KokoroTTS",
                "AudioCommon",
                "Qwen3ASR",
            ]
        ),
        .testTarget(
            name: "SupertonicTTSTests",
            dependencies: [
                "SupertonicTTS",
                "AudioCommon",
                "Qwen3ASR",
            ]
        ),
        .testTarget(
            name: "SpeechEnhancementTests",
            dependencies: [
                "SpeechEnhancement",
                "AudioCommon",
                .product(name: "MLX", package: "mlx-swift"),
            ]
        ),
        .testTarget(
            name: "SpeechRestorationTests",
            dependencies: [
                "SpeechRestoration",
                "AudioCommon",
            ]
        ),
        .testTarget(
            name: "SourceSeparationTests",
            dependencies: [
                "SourceSeparation",
                "AudioCommon",
                .product(name: "MLX", package: "mlx-swift"),
                .product(name: "MLXRandom", package: "mlx-swift"),
            ]
        ),
        .testTarget(
            name: "MusicToolsTests",
            dependencies: ["MusicTools"]
        ),
        .testTarget(
            name: "VibeVoiceTTSTests",
            dependencies: [
                "VibeVoiceTTS",
                "NemotronStreamingASR",
                "AudioCommon",
                .product(name: "MLX", package: "mlx-swift"),
            ],
            resources: [
                .copy("Resources/test_audio.wav")
            ]
        ),
        .testTarget(
            name: "VoxCPM2TTSTests",
            dependencies: [
                "VoxCPM2TTS",
                "AudioCommon",
                "MLXCommon",
                .product(name: "MLX", package: "mlx-swift")
            ]
        ),
        .testTarget(
            name: "MAGNeTMusicGenTests",
            dependencies: [
                "MAGNeTMusicGen",
                "AudioCommon",
                .product(name: "MLX", package: "mlx-swift")
            ]
        ),
        .testTarget(
            name: "StableAudio3MusicGenTests",
            dependencies: [
                "StableAudio3MusicGen",
                "AudioCommon",
                .product(name: "MLX", package: "mlx-swift"),
                .product(name: "MLXNN", package: "mlx-swift"),
            ]
        ),
        .testTarget(
            name: "FlashSRTests",
            dependencies: [
                "FlashSR",
                "AudioCommon",
                .product(name: "MLX", package: "mlx-swift")
            ]
        ),
        .testTarget(
            name: "MagpieTTSTests",
            dependencies: [
                "MagpieTTS",
                "Qwen3ASR",
                "AudioCommon",
                .product(name: "MLX", package: "mlx-swift")
            ]
        ),
        .testTarget(
            name: "MagpieTTSCoreMLTests",
            dependencies: [
                "MagpieTTSCoreML",
                "MagpieTTS",
                "Qwen3ASR",
                "AudioCommon",
            ],
            resources: [.process("Resources")]
        ),
        .testTarget(name: "MossTTSNanoTests", dependencies: ["MossTTSNano", "AudioCommon", "Qwen3ASR"],
                    resources: [.process("Resources")]),
        .testTarget(
            name: "Qwen3ChatTests",
            dependencies: [
                "Qwen3Chat",
                "AudioCommon",
                "MLXCommon",
                .product(name: "MLX", package: "mlx-swift"),
                .product(name: "MLXNN", package: "mlx-swift"),
                // Gemma4AttentionBlockTests imports MLXRandom; without it the
                // whole test bundle fails to build.
                .product(name: "MLXRandom", package: "mlx-swift"),
            ],
            resources: [.copy("Fixtures/Inkling2")]
        ),
        .testTarget(
            name: "FunctionGemmaTests",
            dependencies: [
                "FunctionGemma",
                "AudioCommon",
            ]
        ),
        .testTarget(
            name: "MADLADTranslationTests",
            dependencies: [
                "MADLADTranslation",
                "AudioCommon",
            ]
        ),
        .testTarget(
            name: "RivaTranslationTests",
            dependencies: [
                "RivaTranslation",
                "AudioCommon",
                .product(name: "MLX", package: "mlx-swift"),
            ]
        ),
        .testTarget(
            name: "AudioCLITests",
            dependencies: [
                "AudioCLILib",
                "GLiNER",
                .product(name: "ArgumentParser", package: "swift-argument-parser")
            ]
        ),
        .testTarget(
            name: "AudioServerTests",
            dependencies: [
                "AudioServer", "SpeechRuntime", "VoxtralTTS", "PocketTTS"
            ],
            resources: [
                .copy("Resources/test_audio.wav")
            ]
        ),
        .testTarget(
            name: "SpeechCoreTests",
            dependencies: [
                "SpeechCore",
                "AudioCommon",
                "SpeechVAD",
                "KokoroTTS",
                "ParakeetASR"
            ]
        ),
        .testTarget(
            name: "SpeechUITests",
            dependencies: [
                "SpeechUI",
                "ParakeetStreamingASR",
                "AudioCommon"
            ],
            resources: [
                .copy("Resources/test_audio.wav")
            ]
        ),
        .testTarget(
            name: "SpeechWakeWordTests",
            dependencies: [
                "SpeechWakeWord",
                "AudioCommon"
            ],
            resources: [
                .copy("Resources/fbank_input.wav"),
                .copy("Resources/fbank_reference.bin"),
                .copy("Resources/kws_light_up.wav"),
                .copy("Resources/kws_lovely_child.wav"),
                .copy("Resources/ref_encoder_light_up.bin")
            ]
        ),
        .testTarget(
            name: "Audio2Face3DTests",
            dependencies: [
                "Audio2Face3D",
                "AudioCommon"
            ]
        )
    ],
    // XGrammar's headers need C++17; LocalVQEAECFrontend is C++17-clean.
    cxxLanguageStandard: .cxx17
)
