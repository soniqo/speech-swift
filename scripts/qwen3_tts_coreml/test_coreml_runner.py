import json

import numpy as np
import pytest
from run_coreml import Pipeline, load_tokenizer, step_inputs, sample


def test_local_qwen_tokenizer_preserves_merges_and_special_tokens(tmp_path):
    vocab = {"h": 0, "i": 1, "hi": 2, "<|endoftext|>": 3, "<|im_start|>": 4}
    (tmp_path / "vocab.json").write_text(json.dumps(vocab))
    (tmp_path / "merges.txt").write_text("#version: 0.2\nh i\n")
    (tmp_path / "config.json").write_text('{"model_type":"qwen3_tts_coreml"}')
    (tmp_path / "tokenizer_config.json").write_text(json.dumps({
        "tokenizer_class": "Qwen2Tokenizer",
        "additional_special_tokens": ["<|im_start|>"],
    }))
    tokenizer = load_tokenizer(tmp_path)
    assert tokenizer.encode("<|im_start|>hi", add_special_tokens=False) == [4, 2]


@pytest.mark.parametrize("position", [0, 255, 256, 1023])
def test_position_masks(position):
    data = step_inputs(np.zeros(2048), position, 1024)
    assert data["input_embeds"].shape == (1, 2048, 1, 1)
    assert data["kv_cache_update_mask"].sum() == 1
    assert data["kv_cache_update_mask"][0, position] == 1
    assert (data["key_padding_mask"][0, :position+1] == 0).all()
    assert (data["key_padding_mask"][0, position+1:] < 0).all()

@pytest.mark.parametrize("position", [-1, 1024])
def test_cache_overflow_rejected(position):
    with pytest.raises(ValueError):
        step_inputs(np.zeros(2048), position, 1024)


def test_seeded_sampling_and_nonfinite_rejection():
    logits = np.linspace(-2, 2, 3072)
    assert sample(logits, np.random.default_rng(42)) == sample(logits, np.random.default_rng(42))
    logits[20] = np.nan
    with pytest.raises(ValueError):sample(logits, np.random.default_rng(42))


def test_reject_long_audio_before_inference():
    pipeline = Pipeline.__new__(Pipeline)
    pipeline.config = {"max_seq_len": 1024, "speech_decoder_frames": 125}
    pipeline.prompt = lambda *a: [np.zeros(2048)] * 20
    with pytest.raises(ValueError, match="SpeechDecoder"):
        pipeline.synthesize("hello", np.zeros(2048), max_frames=126)
