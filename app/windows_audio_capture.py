"""Capture the default Windows output using WASAPI loopback.

Run as a child process so stopping capture also releases the audio device.
"""
from __future__ import annotations

import argparse
import json
import sys

import numpy as np


def pcm_packet(frames: np.ndarray) -> bytes:
    """Convert frames at 48 kHz to stereo signed 16-bit PCM."""
    audio = np.asarray(frames, dtype=np.float32)
    if audio.ndim == 1:
        audio = audio[:, None]
    if audio.ndim != 2 or audio.shape[1] == 0:
        raise ValueError("The output device returned no audio channels.")
    if audio.shape[1] == 1:
        audio = np.repeat(audio, 2, axis=1)
    elif audio.shape[1] > 2:
        audio = np.repeat(audio.mean(axis=1, keepdims=True), 2, axis=1)
    audio = np.nan_to_num(audio, nan=0.0, posinf=1.0, neginf=-1.0)
    return np.clip(audio * 32768, -32768, 32767).astype("<i2").tobytes()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("url", nargs="?")
    parser.add_argument("--list-outputs", action="store_true")
    args = parser.parse_args()
    if sys.platform != "win32":
        raise RuntimeError("Windows loopback capture requires Windows.")
    import soundcard as sc

    speaker = sc.default_speaker()
    if speaker is None:
        raise RuntimeError("No default Windows audio output is available.")
    if args.list_outputs:
        print(json.dumps({
            "current_output_id": speaker.id,
            "outputs": [{"id": device.id, "name": device.name} for device in sc.all_speakers()],
        }))
        return
    if not args.url:
        parser.error("A local audio service URL is required.")
    if not args.url.startswith("ws://127.0.0.1:8765/ws/live-audio?"):
        raise ValueError("Only the local Voice Bridge audio service is supported.")
    from websockets.sync.client import connect

    microphone = sc.get_microphone(id=speaker.id, include_loopback=True)
    if not microphone.isloopback:
        raise RuntimeError("The selected device does not support loopback capture.")
    with microphone.recorder(samplerate=48000, blocksize=960) as recorder:
        with connect(args.url, open_timeout=15, proxy=None) as socket:
            print(f"CAPTURE_INFO: Windows loopback is using {speaker.name}.", file=sys.stderr, flush=True)
            while True:
                socket.send(pcm_packet(recorder.record(numframes=960)))


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"CAPTURE_ERROR: Windows audio capture failed: {exc}", file=sys.stderr, flush=True)
        sys.exit(1)
