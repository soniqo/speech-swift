"""Guard the exporter's pinned source, runtime dependencies and install modes."""

from hashlib import sha256
from importlib.metadata import requires, version
from io import BytesIO
from pathlib import Path
import tomllib
from zipfile import ZipFile

import pytest
from packaging.requirements import Requirement
from packaging.utils import canonicalize_name

from qwen_export import build_qwen


def manifest(filename):
    lines = Path(__file__).with_name(filename).read_text().splitlines()
    assert lines.count("./qwen_export") == 1
    entries = (Requirement(line) for line in lines if line.strip() and not line.startswith(("#", "./")))
    return {canonicalize_name(entry.name): entry for entry in entries}


def test_export_requirements_and_install_match():
    installer = manifest("requirements-coreml.txt")
    locked = manifest("requirements-lock.txt")
    assert installer["transformers"] == locked["transformers"] == Requirement("transformers==5.27.1")
    assert version("transformers") in locked["transformers"].specifier
    assert version("qwen-tts") == f"0.1.1+coreml.{build_qwen.REVISION[:8]}"
    assert {"gradio", "pillow", "orjson", "qwen-tts"}.isdisjoint(installer.keys() | locked.keys())


def test_installed_qwen_does_not_require_gradio_for_inference():
    for dependency in map(Requirement, requires("qwen-tts") or []):
        if canonicalize_name(dependency.name) == "gradio":
            assert dependency.marker and not dependency.marker.evaluate({"extra": ""})


def test_reject_unverified_source_before_extraction(tmp_path):
    with pytest.raises(ValueError, match="checksum"):
        build_qwen.prepare_source(b"wrong archive", tmp_path)
    assert not list(tmp_path.iterdir())


def test_prepare_source_changes_only_packaging(tmp_path, monkeypatch):
    archive = BytesIO()
    root = f"Qwen3-TTS-{build_qwen.REVISION}"
    with ZipFile(archive, "w") as source:
        source.writestr(f"{root}/pyproject.toml", '''[project]
version = "0.1.1"
dependencies = [
  "transformers>=5.15.1,<6",
  "gradio",
  "accelerate==1.12.0",
]
''')
        source.writestr(f"{root}/qwen_tts/model.py", b"# original source\n")
    data = archive.getvalue()
    monkeypatch.setattr(build_qwen, "ARCHIVE_SHA256", sha256(data).hexdigest())
    directory = build_qwen.prepare_source(data, tmp_path)
    project = tomllib.loads((directory / "pyproject.toml").read_text())["project"]
    assert project["dependencies"] == ["transformers>=5.15.1,<6", "accelerate==1.12.0"]
    assert project["optional-dependencies"] == {"demo": ["gradio"]}
    assert (directory / "qwen_tts/model.py").read_bytes() == b"# original source\n"
