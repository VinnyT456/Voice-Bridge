# Third-party software in the installers

Voice Bridge's own code is MIT licensed. The macOS and Windows installers also contain
a Python runtime and libraries written by others, each under its own license. The license
files that ship with each library are kept inside `backend/python` in the installed app.

Some bundled components are licensed under the **GNU General Public License**. If you
redistribute an installer, the GPL's terms apply to that redistribution.

| Component | Where it is | License | Source |
| --- | --- | --- | --- |
| eSpeak NG | Built into the sherpa-onnx library | GPL-3.0-or-later | https://github.com/csukuangfj/espeak-ng |
| x264 and x265 | Inside the PyAV (`av`) package, with FFmpeg | GPL-2.0-or-later | https://code.videolan.org/videolan/x264 and https://bitbucket.org/multicoreware/x265_git |
| FFmpeg | Inside the PyAV package | LGPL or GPL, depending on the build | https://ffmpeg.org/ and https://github.com/PyAV-Org/pyav-ffmpeg |
| sherpa-onnx | Speech recognition and voice | Apache-2.0 | https://github.com/k2-fsa/sherpa-onnx |
| CTranslate2, faster-whisper | Translation and recognition | MIT | https://github.com/OpenNMT/CTranslate2 and https://github.com/SYSTRAN/faster-whisper |
| PyTorch, Transformers, SentencePiece | Model preparation | BSD-style and Apache-2.0 | https://github.com/pytorch/pytorch |
| CPython | Python runtime | PSF License | https://github.com/astral-sh/python-build-standalone |

The exact version of every Python package is recorded in `uv.lock`.
Full GPL texts: https://www.gnu.org/licenses/gpl-3.0.txt and https://www.gnu.org/licenses/old-licenses/gpl-2.0.txt

Models are not part of the installers. They download on first use and have their own
licenses, listed in `docs/models.md`.
