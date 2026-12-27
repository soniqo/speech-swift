# Nemotron 3.5 Transcribe

NVIDIA Nemotron 3.5 Transcribe 30B-A4B is an offline speech model with transcription support for 40 languages. NVIDIA reports 34B parameters in total and about 4.3B active parameters, including the audio encoder. [NVIDIA model card and language matrix](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B-NVFP4)

## Architecture

- The frontend transforms 16 kHz mono samples into 128-bin log-mel features.
- The parallel expert encoder uses speech and speaker networks. It combines speech embeddings with speaker activity features and projects them to the language model's hidden size.
- The Nemotron-H decoder alternates Mamba-2, attention, and sparse mixture-of-experts blocks. The audio embeddings occupy the audio placeholder in a text prompt. Decoding returns transcript text.

## Weights

`NemotronTranscribeASR` loads NVIDIA's mixed-precision ModelOpt checkpoint. The release preserves NVIDIA's NVFP4, FP8, and BF16 tensors. The Swift loader feeds packed NVFP4 weights and their scales to MLX, expands FP8 weights to BF16, and retains BF16 weights at their original precision.

| Artifact | Size | License |
|---|---:|---|
| [Nemotron 3.5 Transcribe MLX NVFP4](https://huggingface.co/aufklarer/Nemotron-3.5-Transcribe-30B-A4B-MLX-NVFP4) | 21.58 GB | OpenMDW 1.1 |

Swift downloads the two decoder shards, the perception shard, and configuration and tokenizer files, about 20.04 GB in total. The complete release also contains NVIDIA's CTC alignment and multi-token prediction shards. The Swift transcription path uses greedy decoding and returns plain text.

See the [inference guide](../inference/nemotron-transcribe.md) for CLI and Swift examples.
