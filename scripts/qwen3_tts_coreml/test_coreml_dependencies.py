"""Keep the optional Qwen web demo out of the CoreML export environment."""

import re
from importlib.metadata import requires
from pathlib import Path
from urllib.parse import urlsplit

from packaging.requirements import Requirement
from packaging.utils import canonicalize_name


def manifest(filename):
    lines = Path(__file__).with_name(filename).read_text().splitlines()
    entries = (Requirement(line) for line in lines if line.strip() and not line.startswith("#"))
    return {canonicalize_name(entry.name): entry for entry in entries}


def test_export_requirements_use_the_same_qwen_source():
    installer = manifest("requirements-coreml.txt")
    locked = manifest("requirements-lock.txt")
    qwen = installer["qwen-tts"]
    assert qwen == locked["qwen-tts"]
    assert "demo" not in qwen.extras
    if qwen.url:
        assert re.fullmatch(r"sha256=[0-9a-f]{64}", urlsplit(qwen.url).fragment)
    assert {"gradio", "pillow", "orjson"}.isdisjoint(installer.keys() | locked.keys())


def test_installed_qwen_does_not_require_gradio_for_inference():
    for dependency in map(Requirement, requires("qwen-tts") or []):
        if canonicalize_name(dependency.name) == "gradio":
            assert dependency.marker and not dependency.marker.evaluate({"extra": ""})
