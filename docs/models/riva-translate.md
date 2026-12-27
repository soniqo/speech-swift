# NVIDIA Riva Translate 4B Instruct v2

Riva Translate converts text between English and the non-English locales in NVIDIA's v2 chat template. The Swift package uses the 4-bit MLX export. [NVIDIA model card](https://huggingface.co/nvidia/Riva-Translate-4B-Instruct-v2) · [MLX weights](https://huggingface.co/aufklarer/Riva-Translate-4B-Instruct-v2-MLX-4bit)

| Property | Value |
|---|---|
| Architecture | Mistral decoder, 34 layers, 4.18B parameters |
| Attention | 32 query heads, 8 key/value heads, 128 dimensions per head |
| Context | 8,192 tokens shared by the prompt and output |
| Weights | MLX safetensors, 4-bit affine quantization, group size 64 |
| Bundle | 2.37 GB |
| Weight license | NVIDIA Open Model License |

The `RivaTranslation` product uses the Mistral implementation in MLX Swift LM. Its loader reads the quantization settings from `config.json` and uses the bundled tokenizer and standalone `chat_template.jinja` to build the prompt. The template supplies the target language and regional variety. For example, `en-pt` requests Brazilian Portuguese and `en-pt-pt` requests European Portuguese.

The model files include the NVIDIA Open Model License and notices for the quantized weights. [Pinned upstream checkpoint](https://huggingface.co/nvidia/Riva-Translate-4B-Instruct-v2/tree/040d958b128018ff0bed2542a7b51005e9ea563c)

[Swift usage and benchmarks](../inference/riva-translation.md)
