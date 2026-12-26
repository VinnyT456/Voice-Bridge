from __future__ import annotations

from typing import Any

import numpy as np

from voice_translation import AudioBuffer

_VIRTUAL_DEVICE_MARKERS = (
    "blackhole",
    "soundflower",
    "vb-cable",
    "virtual audio",
    "loopback audio",
    "groundcontrol",
)


class VirtualAudioDeviceError(RuntimeError):
    """The requested virtual microphone cannot be used for audio output."""


def _sounddevice() -> Any:
    try:
        import sounddevice
    except ImportError as exc:
        raise VirtualAudioDeviceError(
            "Virtual microphone output needs the desktop audio package. Restart the app after updating it."
        ) from exc
    return sounddevice


def list_virtual_microphones() -> list[dict[str, int | str]]:
    """Return virtual devices that can both receive and provide audio."""
    sounddevice = _sounddevice()
    try:
        devices = sounddevice.query_devices()
    except Exception as exc:
        raise VirtualAudioDeviceError("Could not read the available audio devices.") from exc
    matches: list[dict[str, int | str]] = []
    for index, device in enumerate(devices):
        name = str(device.get("name", ""))
        normalized_name = name.casefold()
        if not any(marker in normalized_name for marker in _VIRTUAL_DEVICE_MARKERS):
            continue
        if int(device.get("max_input_channels", 0)) < 1:
            continue
        if int(device.get("max_output_channels", 0)) < 1:
            continue
        matches.append({"id": index, "name": name})
    return matches


def _virtual_device(device_id: int) -> tuple[Any, dict[str, Any]]:
    sounddevice = _sounddevice()
    try:
        device = sounddevice.query_devices(device_id)
    except Exception as exc:
        raise VirtualAudioDeviceError("That virtual microphone is no longer available.") from exc

    name = str(device.get("name", ""))
    normalized_name = name.casefold()
    is_virtual = any(marker in normalized_name for marker in _VIRTUAL_DEVICE_MARKERS)
    if (
        not is_virtual
        or int(device.get("max_input_channels", 0)) < 1
        or int(device.get("max_output_channels", 0)) < 1
    ):
        raise VirtualAudioDeviceError(
            "Choose a virtual microphone such as BlackHole or Soundflower."
        )
    return sounddevice, device


def play_to_virtual_microphone(audio: AudioBuffer, device_id: int) -> None:
    """Send synthesized speech to a virtual device, never to the default speakers."""
    sounddevice, device = _virtual_device(device_id)
    channels = max(1, int(audio.channels))
    samples = np.asarray(audio.samples, dtype=np.float32).reshape(-1, channels)
    if not samples.size:
        raise VirtualAudioDeviceError("The translated voice did not contain any audio.")

    max_channels = int(device.get("max_output_channels", 0))
    if channels == 1 and max_channels >= 2:
        samples = np.repeat(samples, 2, axis=1)
    elif channels > max_channels:
        samples = samples[:, :max_channels]

    try:
        sample_rate = int(audio.sample_rate)
        try:
            sounddevice.check_output_settings(
                device=device_id,
                channels=samples.shape[1],
                samplerate=sample_rate,
                dtype="float32",
            )
        except Exception:
            device_rate = int(float(device.get("default_samplerate", sample_rate)))
            if device_rate <= 0:
                raise
            from math import gcd
            from scipy.signal import resample_poly

            common_rate = gcd(sample_rate, device_rate)
            samples = resample_poly(
                samples,
                device_rate // common_rate,
                sample_rate // common_rate,
                axis=0,
            ).astype(np.float32, copy=False)
            sample_rate = device_rate
            sounddevice.check_output_settings(
                device=device_id,
                channels=samples.shape[1],
                samplerate=sample_rate,
                dtype="float32",
            )
        sounddevice.play(
            samples,
            samplerate=sample_rate,
            device=device_id,
            blocking=True,
            latency="low",
        )
    except Exception as exc:
        raise VirtualAudioDeviceError(
            f"Could not send translated speech to {device.get('name', 'the virtual microphone')}."
        ) from exc
