"""Build the pinned Qwen3-TTS source with the demo dependency optional."""

from contextlib import chdir
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen
from zipfile import ZipFile

# QwenLM/Qwen3-TTS#360 supports Transformers 5. Retain the optional demo
# packaging from #402 until both changes are available in a release.
REVISION = "00969daa8064e23adc9e5f52cdf20cf247f94159"
ARCHIVE_SHA256 = "545855ad56ddbddc237b746922aed5c789ca21e901347e68d5ee0deecfd2bd58"
URL = f"https://github.com/QwenLM/Qwen3-TTS/archive/{REVISION}.zip"


def prepare_source(archive: bytes, directory: Path) -> Path:
    if sha256(archive).hexdigest() != ARCHIVE_SHA256:
        raise ValueError("Qwen3-TTS archive checksum mismatch")

    with ZipFile(BytesIO(archive)) as source:
        source.extractall(directory)
    root = directory / f"Qwen3-TTS-{REVISION}"
    project = root / "pyproject.toml"
    metadata = project.read_text(encoding="utf-8")
    if metadata.count('  "gradio",\n') != 1 or '[project.optional-dependencies]' in metadata:
        raise ValueError("Unexpected Qwen3-TTS dependency metadata")
    metadata = metadata.replace('  "gradio",\n', '')
    metadata += '\n[project.optional-dependencies]\ndemo = ["gradio"]\n'
    metadata = metadata.replace('version = "0.1.1"', f'version = "0.1.1+coreml.{REVISION[:8]}"')
    project.write_text(metadata, encoding="utf-8")
    return root


def build_wheel(wheel_directory, config_settings=None, metadata_directory=None):
    """Delegate the isolated build to Qwen's original setuptools backend."""
    from setuptools import build_meta

    output = str(Path(wheel_directory).resolve())
    with urlopen(URL, timeout=60) as response:
        archive = response.read(12 * 1024 * 1024)
    with TemporaryDirectory() as temp:
        with chdir(prepare_source(archive, Path(temp))):
            return build_meta.build_wheel(output, config_settings)
