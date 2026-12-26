<p align="center">
  <img src="ui/assets/app-icon-light.svg" width="96" height="96" alt="Voice Bridge icon">
</p>

<h1 align="center">Voice Bridge</h1>

A desktop app for local speech translation. Listen to your microphone or computer audio, read live captions, and optionally play the translated voice through a virtual microphone.

English and Chinese work in both directions. English and Russian work in either direction.

![Voice Bridge speech flow from audio input through recognition and translation to captions and voice](docs/images/speech-flow.svg)

## Demo

![Captions arriving in Voice Bridge as an English and Chinese conversation goes back and forth](docs/images/demo.gif)

The demo shows the app's interface with a scripted sample conversation, so its timing is not a speed measurement. See [Benchmarks](docs/benchmark.md) for measured numbers.

## App screenshots

### Voice

![Voice page with session controls beside live English and Chinese captions](docs/images/voice.png)

### Dark theme

![Voice page in the dark theme with four translated phrases](docs/images/voice-dark.png)

### Menu bar controls

<img src="docs/images/menubar.png" width="410" alt="Small menu bar window with session controls and the latest captions">

### Models

![Models page with download buttons for single, selected, and all models](docs/images/models.png)

### Settings

![Settings page with speech and processor preferences](docs/images/settings.png)

## Download

Installers for Apple silicon Macs and 64-bit Windows are on the [Releases page](https://github.com/VinnyT456/Voice-Bridge/releases). Read [Install notes](docs/install.md) first: the builds are unsigned, so your computer warns you on first launch.

## Requirements

These apply to running from source. The installers bring their own Python.

- **macOS or Windows.** Linux is not supported: there is no system-audio capture for it.
- **Python 3.11–3.13.** uv can install it for you.
- **Disk and download space.** English–Chinese setup downloads about 1.7 GB of models and keeps about 1.8 GB on disk. About 0.9 GB is in `models/`; the rest, including Whisper, is in the Hugging Face cache (by default `~/.cache/huggingface`). Russian adds about 1 GB of downloads, and the optional SenseVoice model uses about 230 MB. A source build also needs a few GB for the Python environment and Rust build output.

## Get started

Install [uv](https://docs.astral.sh/uv/), Node.js, Rust, and the [Tauri prerequisites](https://v2.tauri.app/start/prerequisites/). On macOS, install Xcode Command Line Tools for computer audio capture. On Windows, install the Microsoft C++ Build Tools and WebView2 Runtime as described in the Tauri prerequisites.

From the project folder, run

```sh
npm install
npm run dev
```

The desktop app starts the Python service automatically. The first launch may take a few minutes to prepare the environment and download models.

1. Open **Models**, select a language direction, and choose **Prepare models** if needed. You can also download single models, a selection, or all of them.
2. Open **Voice**, select an audio source and direction, then choose **Start listening**.
3. Read the captions or use **Play voice** to hear a translation. New phrases appear at the bottom; scroll up to read earlier ones (up to 500), and use **Jump to latest** to return. Play voice is available on the latest 30 phrases.

You can pick a microphone, mute it with the button or **Cmd/Ctrl+Alt+Shift+M** (works while the app is in the background), and use **Stop speaking** to cut off translated speech.

For faster and more accurate Chinese captions, also download **Chinese captions and short previews** (the optional SenseVoice model) in **Models**.

Allow microphone access when prompted. Computer audio capture works on macOS and Windows. On macOS, allow Screen & System Audio Recording when prompted. On Windows, capture follows the default audio output device.

To send translated speech to another app on macOS, install a virtual audio device such as BlackHole, then select it in Voice Bridge and as the microphone in the other app. Virtual microphone output on Windows is untested and may not detect VB-Cable.

When translation falls behind, the oldest waiting phrases are skipped and counted under **Settings → Timing and health**.

## Settings and models

Use **Settings** to adjust speed and quality. **Voice** controls caption refinement and translated speech. **Models** downloads and removes models. The language menu in the header switches the whole app between English, Chinese, and Russian.

Models run locally after downloading. Captions leave the app only when you copy them (**Copy** or **Copy all**) or choose **Save captions**, which writes to your Downloads folder. Audio is kept in memory for playback during the session.

Copy `.env.example` to `.env` to customize defaults. Restart the app after editing it. Processor and processing changes made in the app are also written to `.env`.

The personal glossary is saved in `settings.json` in your user config folder: `~/Library/Application Support/Voice Bridge/` on macOS, or `%APPDATA%\Voice Bridge\` on Windows.

- [Settings reference](docs/settings.md)
- [Models and licenses](docs/models.md)
- [Benchmarks](docs/benchmark.md)

## Project layout

| Folder | Purpose |
| --- | --- |
| `ui/` | Desktop interface |
| `src-tauri/` | Desktop shell and macOS and Windows audio capture |
| `app/` | Local API, live sessions, and model management |
| `src/voice_translation/` | Reusable Python translation SDK |
| `scripts/` | Model preparation and benchmarking |
| `tests/` | Automated Python tests |

## Python SDK

The core package is `voice_translation`. It provides audio types, speech segmentation, and a translation pipeline. Supply your own model providers or install the `local-cpu` extra for the local providers.

```python
from voice_translation import TranslationPipeline
from voice_translation.providers import LocalCPUConfig, LocalCPUModels

models = LocalCPUModels(LocalCPUConfig())
pipeline = TranslationPipeline(models, models, models, direction="both")
# In an async function, pass an AudioChunk to:
# result = await pipeline.process_segment(chunk)
```

The SDK leaves audio capture and playback to your application.

## Development

See [Contributing](CONTRIBUTING.md) for setup and checks.

To publish a release, set the version in `src-tauri/tauri.conf.json`, then push a matching tag such as `v0.1.0`. The [Release workflow](.github/workflows/release.yml) builds both installers, starts the packaged backend on each system, and publishes them. It can also be run by hand from the Actions tab to test a build without publishing.

## License

The code in this repository is released under the [MIT License](LICENSE). The installers also contain third-party software, some under the GPL: see [Third-party notices](THIRD_PARTY_NOTICES.md). Model weights are not covered by it; each has its own license. The Russian voice is **noncommercial** (CC BY-NC-SA 4.0). See [Models and licenses](docs/models.md).
