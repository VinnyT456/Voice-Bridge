# Contributing

## Set up

Install uv, Node.js, Rust, and the [Tauri prerequisites](https://v2.tauri.app/start/prerequisites/). From the repository root, run

```sh
npm install
npm run dev
```

Tauri starts the local Python service on port 8765. For API development without the desktop app, run

```sh
uv run --extra desktop --extra local-cpu --extra convert python -m uvicorn app.api:app --host 127.0.0.1 --port 8765
```

Stop the desktop app before starting the API separately.

## Checks

Install Python dependencies and run the unit tests

```sh
uv sync --locked --extra desktop --extra local-cpu
uv run --no-sync python -m unittest discover -s tests -v
```

Check the interface scripts

```sh
node --check ui/app.js
node --check ui/menubar.js
node --check ui/locale.js
node --check ui/audio-controls.js
node --check ui/theme-init.js
node --check ui/pcm-capture-worklet.js
```

Use `npm run dev` for desktop changes. Computer audio capture uses Xcode Command Line Tools on macOS and WASAPI loopback on Windows.

## Changes

Keep downloaded models, virtual environments, local settings, and build output out of commits. Commit lockfile changes with dependency changes. Update the relevant docs when behavior or setup changes.

Model weights have their own licenses. See [Models and licenses](docs/models.md) before redistributing weights.
