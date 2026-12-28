# ISSEN-EOT

[ISSEN-EOT](https://huggingface.co/isseninc/issen-eot) predicts user turn
completion from the last 15 seconds of mono PCM at 16 kHz. A caller can
provide the preceding assistant utterance, conversation history, a partial
transcript and VAD timing. Both the detector and its
[Qwen3-ASR-1.7B backbone](https://huggingface.co/Qwen/Qwen3-ASR-1.7B) use
Apache 2.0.

The detector retains Qwen3-ASR's log-mel frontend and audio and text
transformers. Learned projections inject acoustic states from three encoder
layers before the audio projection. A separate attention pool compares the
last 16 acoustic frames with up to 48 preceding frames. The end-of-turn
head combines that comparison, 16 DSP prosody features and four text
decoder states. Its output adjusts the difference between the decoder's
`yes` and `no` logits. One causal text pass produces the score.

The Core ML bundle contains three compiled models. The audio graph
produces the audio embeddings and pooled acoustic features. The two text
stages share the causal mask and pass intermediate decoder states to the
readout. The final stage retains the two-token logit projection. The INT8
variant stores eligible weights using symmetric per-channel quantization
and uses FP16 activations.

The BF16 MLX bundle stores the tuned audio encoder and LoRA-merged text
decoder in BF16, with FP32 auxiliary heads. The Core ML bundle occupies
about 1.93 GiB in INT8 or 3.83 GiB in FP16. The MLX bundle occupies about
3.9 GiB.

See the [inference guide](../inference/issen-eot.md) for export and Swift
usage.
