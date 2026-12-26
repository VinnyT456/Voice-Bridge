"""Explicitly install the pinned SenseVoice model into its managed directory."""
from __future__ import annotations

import hashlib
import os
import shutil
import tarfile
import tempfile
import urllib.request
from pathlib import Path

URL = (
    "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/"
    "sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2024-07-17.tar.bz2"
)
SHA256 = "7d1efa2138a65b0b488df37f8b89e3d91a60676e416f515b952358d83dfd347e"
ARCHIVE_ROOT = "sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2024-07-17"
FILES = ("model.int8.onnx", "tokens.txt")


def _download(path: Path) -> None:
    digest = hashlib.sha256()
    with urllib.request.urlopen(URL, timeout=60) as response, path.open("xb") as output:
        while chunk := response.read(1024 * 1024):
            digest.update(chunk)
            output.write(chunk)
    if digest.hexdigest() != SHA256:
        raise ValueError("The SenseVoice archive failed its SHA-256 check.")


def _extract(archive: Path, destination: Path) -> None:
    wanted = {f"{ARCHIVE_ROOT}/{name}": name for name in FILES}
    seen = set()
    destination.mkdir()
    with tarfile.open(archive, "r|bz2") as bundle:
        for member in bundle:
            name = wanted.get(member.name)
            if name is None:
                continue
            if not member.isfile() or name in seen:
                raise ValueError("Invalid SenseVoice archive member.")
            source = bundle.extractfile(member)
            if source is None:
                raise ValueError("Missing SenseVoice archive data.")
            with source, (destination / name).open("xb") as output:
                shutil.copyfileobj(source, output)
            seen.add(name)
    if seen != set(FILES):
        raise ValueError("The SenseVoice archive is incomplete.")


def prepare_sensevoice(destination: Path) -> bool:
    """Install atomically. Return False when the model is already present."""
    destination = Path(os.path.abspath(destination))
    if any(path.is_symlink() for path in (destination, *destination.parents)):
        raise ValueError("The SenseVoice model location contains a symbolic link.")
    if destination.exists():
        if destination.is_dir() and all((destination / name).is_file() for name in FILES):
            return False
        raise ValueError("The SenseVoice model location already exists and is incomplete.")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as temporary:
        staging = Path(temporary)
        archive = staging / "model.tar.bz2"
        _download(archive)
        _extract(archive, staging / "model")
        if destination.exists() or destination.is_symlink():
            raise ValueError("The SenseVoice model location already exists.")
        os.rename(staging / "model", destination)
    return True


if __name__ == "__main__":
    from app.config import settings
    from app.model_storage import ModelStorage
    from app.config import ROOT_DIR

    destination = ModelStorage(ROOT_DIR, settings).check_sensevoice_install()
    prepare_sensevoice(destination)
