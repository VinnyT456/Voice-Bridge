from __future__ import annotations

import threading
from typing import Any


class AudioRuntime:
    """Shared state for local microphone and computer-audio sessions."""

    def __init__(self, models: Any, *, vad_mode: int, vad_silence_ms: int,
                 whisper_refinement: bool = True, speech_output: bool = True) -> None:
        self.models = models
        self._vad_mode = vad_mode
        self._vad_silence_ms = vad_silence_ms
        self._whisper_refinement = whisper_refinement
        self._speech_output = speech_output
        self._sessions: dict[str, str] = {}
        self._lock = threading.Lock()

    @property
    def is_active(self) -> bool:
        with self._lock:
            return bool(self._sessions)

    @property
    def vad_mode(self) -> int:
        with self._lock:
            return self._vad_mode

    @property
    def vad_silence_ms(self) -> int:
        with self._lock:
            return self._vad_silence_ms

    @property
    def processing_options(self) -> tuple[bool, bool]:
        with self._lock:
            return self._whisper_refinement, self._speech_output

    def set_processing_options(self, *, whisper_refinement: bool, speech_output: bool) -> None:
        with self._lock:
            self._whisper_refinement = whisper_refinement
            self._speech_output = speech_output

    def start_session(self, session_id: str, source: str) -> None:
        with self._lock:
            self._sessions[session_id] = source

    def stop_session(self, session_id: str) -> None:
        with self._lock:
            self._sessions.pop(session_id, None)

    def set_vad(self, *, mode: int, silence_ms: int) -> None:
        if not 0 <= mode <= 3:
            raise ValueError("Speech detection must be between 0 and 3.")
        if not 300 <= silence_ms <= 1000:
            raise ValueError("End-of-speech pause must be between 300 and 1000 ms.")
        with self._lock:
            self._vad_mode = mode
            self._vad_silence_ms = silence_ms

    def status(self) -> dict[str, Any]:
        with self._lock:
            active_sources = sorted(set(self._sessions.values()))
            vad_mode = self._vad_mode
            vad_silence_ms = self._vad_silence_ms
            whisper_refinement = self._whisper_refinement
            speech_output = self._speech_output
        return {
            "live_audio_active": bool(active_sources),
            "active_audio_sources": active_sources,
            "vad_mode": vad_mode,
            "vad_silence_ms": vad_silence_ms,
            "whisper_refinement": whisper_refinement,
            "speech_output": speech_output,
            "models": self.models.status(),
        }
