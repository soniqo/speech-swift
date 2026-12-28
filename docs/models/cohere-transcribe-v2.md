# Cohere Transcribe 2 and Nano

Cohere released Transcribe 2 and Transcribe 2 Nano under Apache 2.0 on December 7, 2026. Both transcribe speech in 14 languages. [Transcribe 2 model card](https://huggingface.co/CohereLabs/cohere-transcribe-2.0) · [Nano model card](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano)

| Model | Parameters | Encoder | Decoder |
|---|---:|---|---|
| Transcribe 2 | 2B | 48 layers, width 1280 | 8 layers |
| Transcribe 2 Nano | 450M | 24 layers, width 768 | 4 layers |

The `CohereTranscribeASR` product uses the shared Cohere log-Mel frontend. The v2 models downsample the features by eight, then apply FastConformer blocks with rotary attention, QK RMS normalization, and SwiGLU. The decoder uses grouped-query self-attention, caches the audio keys and values per chunk, and ties the token embedding to the output projection.

Swift accepts the upstream BF16 checkpoints and MLX Audio affine-weight exports. The loader converts the upstream convolution tensors to MLX layouts and verifies the encoder and decoder parameters. The Swift interface returns text with verbatim or clean decoding. Cohere's weight bundles also include separate heads for word alignment.

The published INT8 bundles use affine quantization with group size 64. They keep the alignment heads in FP32 and include the upstream tokenizer and processor configuration. [Transcribe 2 INT8, 2.57 GB](https://huggingface.co/aufklarer/Cohere-Transcribe-2-2B-MLX-8bit) · [Nano INT8, 567 MB](https://huggingface.co/aufklarer/Cohere-Transcribe-2-Nano-MLX-8bit)

## Cohere release benchmarks

| WER | Transcribe 2 | Transcribe 2 Nano | March 2026 |
|---|---:|---:|---:|
| English Open ASR Leaderboard, seven datasets | 4.39% | 5.22% | 6.26% |
| FLEURS, 14 languages | 2.99% | 4.51% | 5.31% |

These are Cohere's release measurements. [Cohere benchmark methodology](https://docs.cohere.com/v2/docs/transcribe)

[Swift and CLI inference](../inference/cohere-transcribe-v2.md)
