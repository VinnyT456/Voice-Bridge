# CLAUDE.md

Voice Bridge is a desktop app for local live speech translation (English/Chinese both ways, English/Russian one way at a time). Speech processing runs on the user's machine.

## Commands

```sh
npm install && npm run dev      # desktop app; starts the API on 127.0.0.1:8765
uv sync --locked --extra desktop --extra local-cpu
uv run --no-sync python -m unittest discover -s tests -v
node --check ui/app.js && node --check ui/menubar.js && node --check ui/locale.js && node --check ui/audio-controls.js
cargo check --locked            # run inside src-tauri/
```

API without the desktop shell (stop the app first):

```sh
uv run --extra desktop --extra local-cpu --extra convert python -m uvicorn app.api:app --host 127.0.0.1 --port 8765
```

## Layout

| Path | Contents |
| --- | --- |
| `app/` | FastAPI service, live sessions (`live_audio.py`), model setup and storage |
| `src/voice_translation/` | Reusable SDK: VAD segmentation (`audio.py`), pipeline, local providers (`providers/local_cpu.py`) |
| `ui/` | Static interface. `app.js` is the main window, `menubar.js` the tray window, `locale.js` the UI strings, `base.css` the colors and controls both windows share |
| `src-tauri/` | Tauri shell, macOS Swift and Windows system-audio capture |
| `scripts/` | Model download, conversion and benchmarking |

## Audio flow

48 kHz stereo PCM arrives on `/ws/live-audio`. `UtteranceSegmenter` (Silero VAD, WebRTC fallback) cuts phrases, sherpa-onnx streaming ASR gives partials, then GigaAM (English, Russian) or SenseVoice (Chinese) refines with Whisper as the fallback, CTranslate2 translates and sherpa-onnx TTS speaks. Events go out on `/ws`.

## Things to know

- Settings come from `.env` (see `.env.example`). A new setting usually touches `app/config.py`, `.env.example`, `docs/settings.md`, `app/api.py` and the UI.
- A change to transcript events may need both `ui/app.js` and `ui/menubar.js`.
- Add new UI strings to `ui/locale.js`, in both the Chinese and the Russian map. Text with a number or name in it needs a pattern there.
- `models/` is downloaded at runtime and never committed. Model weights have their own licenses (`docs/models.md`).
- Audio and transcripts stay in memory unless the user exports them. Keep processing local by default.
- Update the docs when behaviour or setup changes, and commit lockfile changes with dependency changes.
- Judge recognition changes against `scripts/benchmark_accuracy.py` (see `docs/benchmark.md`), not unit tests alone.
