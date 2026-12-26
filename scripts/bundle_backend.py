"""Build the self-contained Python backend that installers ship.

Writes src-tauri/target/voice-bridge-backend: a relocatable CPython with the locked
dependencies, plus the app code. Run it with uv on the system being packaged.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "src-tauri" / "target" / "voice-bridge-backend"
PYTHON_VERSION = "3.12"
EXTRAS = ("desktop", "local-cpu", "convert")


def run(*command: object) -> None:
    subprocess.run([str(part) for part in command], cwd=ROOT, check=True)


def main() -> None:
    shutil.rmtree(OUTPUT, ignore_errors=True)
    OUTPUT.mkdir(parents=True)
    downloads = OUTPUT.with_name("voice-bridge-python")
    shutil.rmtree(downloads, ignore_errors=True)
    run("uv", "python", "install", PYTHON_VERSION, "--install-dir", downloads, "--no-bin")
    installed = next(path for path in downloads.iterdir()
                     if path.name.startswith("cpython-") and not path.is_symlink())
    shutil.copytree(installed, OUTPUT / "python", symlinks=False)
    shutil.rmtree(downloads)
    python = OUTPUT / "python" / ("python.exe" if os.name == "nt" else "bin/python3")

    requirements = OUTPUT / "requirements.txt"
    run("uv", "export", "--locked", "--no-dev", "--no-emit-project", "--quiet",
        *(part for extra in EXTRAS for part in ("--extra", extra)),
        "--output-file", requirements)
    install = ("uv", "pip", "install", "--python", python, "--break-system-packages",
               "--link-mode", "copy")
    run(*install, "--require-hashes", "--requirement", requirements)
    run(*install, "--no-deps", ".")
    requirements.unlink()

    ignore = shutil.ignore_patterns("__pycache__")
    shutil.copytree(ROOT / "app", OUTPUT / "app", ignore=ignore)
    shutil.copytree(ROOT / "scripts", OUTPUT / "scripts", ignore=ignore)
    for name in ("LICENSE", "THIRD_PARTY_NOTICES.md"):
        shutil.copy2(ROOT / name, OUTPUT / name)

    # Headers, static libraries and caches are only needed to build extensions.
    for cache in list(OUTPUT.rglob("__pycache__")):
        shutil.rmtree(cache, ignore_errors=True)
    for torch in OUTPUT.glob("python/**/site-packages/torch"):
        shutil.rmtree(torch / "include", ignore_errors=True)
        for library in torch.glob("lib/*.lib"):
            library.unlink()

    run(python, "-c", "import ctranslate2, faster_whisper, sherpa_onnx, torch, "
        "uvicorn, voice_translation")
    size = sum(path.stat().st_size for path in OUTPUT.rglob("*") if path.is_file())
    print(f"Bundled backend: {size / 1e9:.2f} GB at {OUTPUT}")


if __name__ == "__main__":
    sys.exit(main())
