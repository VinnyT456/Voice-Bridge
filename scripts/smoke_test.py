"""Start a bundled backend the way the installed app does and check it answers.

Usage: python scripts/smoke_test.py <path to the backend folder inside the app>
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

PORT = 8765


def main() -> None:
    backend = Path(sys.argv[1]).resolve()
    python = backend / "python" / ("python.exe" if os.name == "nt" else "bin/python3")
    # Nothing from the checkout or the runner's own Python and uv may help.
    env = {key: value for key, value in os.environ.items()
           if key not in {"PYTHONHOME", "PYTHONPATH", "VIRTUAL_ENV"}}
    env["PATH"] = os.environ.get("SYSTEMROOT", "") + r"\System32" if os.name == "nt" else "/usr/bin:/bin"
    env.update(PYTHONDONTWRITEBYTECODE="1", PYTHONNOUSERSITE="1", PYTHONUTF8="1")

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as data:
        env["VOICE_BRIDGE_DATA_DIR"] = data
        subprocess.run([python, "-c",
                        "import ctranslate2, faster_whisper, sherpa_onnx, torch, sentencepiece, "
                        "sounddevice, voice_translation, scripts.prepare_models"],
                       cwd=backend, env=env, check=True)
        server = subprocess.Popen([python, "-m", "uvicorn", "app.api:app",
                                   "--host", "127.0.0.1", "--port", str(PORT)],
                                  cwd=backend, env=env)
        try:
            deadline = time.monotonic() + 180
            while True:
                if server.poll() is not None:
                    raise SystemExit(f"The backend exited with code {server.returncode}.")
                try:
                    with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/api/status", timeout=5) as reply:
                        status = json.load(reply)
                    break
                except OSError:
                    if time.monotonic() > deadline:
                        raise SystemExit("The backend did not answer within three minutes.")
                    time.sleep(1)
            print("Backend answered:", json.dumps(status)[:300])
        finally:
            server.terminate()
            server.wait(timeout=30)


if __name__ == "__main__":
    main()
