from __future__ import annotations

import logging
from collections import deque
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import webrtcvad
from scipy.signal import butter, firwin, lfilter, resample_poly, sosfilt, sosfiltfilt

logger = logging.getLogger(__name__)

VOICE_RATE = 48_000
VOICE_CHANNELS = 2
FRAME_MS = 20
FRAME_SAMPLES = VOICE_RATE * FRAME_MS // 1000
FRAME_BYTES = FRAME_SAMPLES * VOICE_CHANNELS * 2
MIN_UTTERANCE_FRAMES = 3
MAX_UTTERANCE_FRAMES = 600
SPECULATIVE_SILENCE_FRAMES = 6
MIN_SPECULATIVE_REMAINING_FRAMES = 5
# Continuous audio (videos, calls) rarely pauses. Short phrases wait longer for the
# rest of the sentence, and long ones end at the first small pause.
CONTINUOUS_SHORT_FRAMES = 100
CONTINUOUS_SHORT_SILENCE_FRAMES = 30
CONTINUOUS_LONG_FRAMES = 350
CONTINUOUS_LONG_SILENCE_FRAMES = 15
# At the length limit, split at the quietest point in this many recent frames.
SPLIT_SEARCH_FRAMES = 150
SPLIT_WINDOW_FRAMES = 5
PRE_ROLL_FRAMES = 6
SILERO_PRE_ROLL_FRAMES = 10
# Speech probability needed to open an utterance, indexed by VAD_MODE.
SILERO_THRESHOLDS = (0.3, 0.4, 0.5, 0.6)
# Silero carries memory between windows and can stay stuck on "no speech" after music.
# For computer audio, clear it after this many 32 ms windows without speech. Microphones
# keep it, because without that memory a steady hum starts to look like speech.
SILERO_IDLE_RESET_WINDOWS = 62


class SpeechAudioFilter:
    """Apply a low-cost speech-band filter to remove rumble and hiss."""

    SAMPLE_RATE = 16_000

    def __init__(self) -> None:
        self._sos = butter(
            2,
            (80, 7_200),
            btype="bandpass",
            fs=self.SAMPLE_RATE,
            output="sos",
        )
        self._zi = np.zeros((self._sos.shape[0], 2), dtype=np.float64)

    def reset(self) -> None:
        self._zi.fill(0)

    def process_stream(self, samples: np.ndarray, *, reset: bool = False) -> np.ndarray:
        """Filter successive chunks without introducing boundaries between them."""
        if reset:
            self.reset()
        audio = np.asarray(samples, dtype=np.float32).reshape(-1)
        if not audio.size:
            return audio
        filtered, self._zi = sosfilt(self._sos, audio, zi=self._zi)
        return filtered.astype(np.float32)

    def process_segment(self, samples: np.ndarray) -> np.ndarray:
        """Filter a complete utterance without a phase shift."""
        audio = np.asarray(samples, dtype=np.float32).reshape(-1)
        if audio.size < 24:
            return self.process_stream(audio, reset=True)
        return sosfiltfilt(self._sos, audio).astype(np.float32)


@lru_cache(maxsize=1)
def _silero_session():
    """Load the Silero VAD weights that ship inside faster-whisper."""
    import onnxruntime
    from faster_whisper.utils import get_assets_path

    options = onnxruntime.SessionOptions()
    options.inter_op_num_threads = 1
    options.intra_op_num_threads = 1
    options.log_severity_level = 4
    return onnxruntime.InferenceSession(
        f"{get_assets_path()}/silero_vad_v6.onnx",
        providers=["CPUExecutionProvider"],
        sess_options=options,
    )


class SileroVad:
    """Streaming Silero VAD with the same ``is_speech`` call as ``webrtcvad.Vad``."""

    _WINDOW = 512
    _CONTEXT = 64

    def __init__(self, mode: int = 2, *, reset_when_idle: bool = False) -> None:
        self._reset_when_idle = reset_when_idle
        self._session = _silero_session()
        self._threshold = SILERO_THRESHOLDS[mode]
        # 48 kHz to 16 kHz with filter state carried between frames.
        self._taps = firwin(48, 7_600, fs=VOICE_RATE)
        self._zi = np.zeros(self._taps.size - 1)
        self._pending = np.empty(0, dtype=np.float32)
        self._context = np.zeros(self._CONTEXT, dtype=np.float32)
        self._h = np.zeros((1, 1, 128), dtype=np.float32)
        self._c = np.zeros((1, 1, 128), dtype=np.float32)
        self._speaking = False
        self._idle_windows = 0

    def is_speech(self, data: bytes, sample_rate: int) -> bool:
        audio = np.frombuffer(data, dtype=np.int16).astype(np.float64) / 32768.0
        filtered, self._zi = lfilter(self._taps, 1.0, audio, zi=self._zi)
        self._pending = np.concatenate([self._pending, filtered[::3].astype(np.float32)])
        while self._pending.size >= self._WINDOW:
            window, self._pending = self._pending[: self._WINDOW], self._pending[self._WINDOW :]
            batch = np.concatenate([self._context, window])[None, :]
            output, self._h, self._c = self._session.run(
                None, {"input": batch, "h": self._h, "c": self._c}
            )
            self._context = window[-self._CONTEXT :]
            # A lower threshold to stay open than to open avoids flicker mid-word.
            threshold = self._threshold - (0.15 if self._speaking else 0.0)
            self._speaking = float(np.squeeze(output)) >= threshold
            self._idle_windows = 0 if self._speaking else self._idle_windows + 1
            if self._reset_when_idle and self._idle_windows >= SILERO_IDLE_RESET_WINDOWS:
                self._idle_windows = 0
                self._h = np.zeros_like(self._h)
                self._c = np.zeros_like(self._c)
        return self._speaking


def _create_vad(mode: int, continuous: bool = False):
    """Prefer Silero, which ignores keyboard and fan noise. Fall back to WebRTC."""
    try:
        return SileroVad(mode, reset_when_idle=continuous), SILERO_PRE_ROLL_FRAMES
    except Exception:
        logger.info("Silero VAD is unavailable; using WebRTC VAD", exc_info=True)
        return webrtcvad.Vad(mode), PRE_ROLL_FRAMES


@dataclass(frozen=True)
class StreamingAudioUpdate:
    """One VAD-delimited batch of audio for a streaming recognizer."""

    samples: np.ndarray
    started: bool = False
    ended: bool = False
    segment: np.ndarray | None = None
    speculative_segment: np.ndarray | None = None
    # True on the final update when only silence followed the speculative segment.
    speculation_valid: bool = False


class UtteranceSegmenter:
    """Split 48 kHz stereo PCM into mono float32 16 kHz utterances."""

    def __init__(
        self, vad_mode: int = 2, silence_ms: int = 500, *, speculative: bool = False,
        continuous: bool = False,
    ) -> None:
        self._vad, pre_roll = _create_vad(vad_mode, continuous)
        self._silence_frames = max(1, silence_ms // FRAME_MS)
        self._speculative = speculative
        self._continuous = continuous
        self._pre_roll: deque[np.ndarray] = deque(maxlen=pre_roll)
        self._frames: list[np.ndarray] = []
        self._active = False
        self._quiet = 0
        self._voiced = 0
        self._speculated = False
        self._packet_remainder = b""

    def _silence_needed(self) -> int:
        """Quiet frames that end the current phrase."""
        if self._continuous:
            spoken = len(self._frames) - self._quiet
            if spoken < CONTINUOUS_SHORT_FRAMES:
                return max(self._silence_frames, CONTINUOUS_SHORT_SILENCE_FRAMES)
            if spoken >= CONTINUOUS_LONG_FRAMES:
                return min(self._silence_frames, CONTINUOUS_LONG_SILENCE_FRAMES)
        return self._silence_frames

    def _split_long_phrase(self) -> list[np.ndarray]:
        """Drop the frames after the quietest recent point and return them."""
        recent = self._frames[-SPLIT_SEARCH_FRAMES:]
        energy = np.array([np.mean(np.square(frame, dtype=np.float64)) for frame in recent])
        window = np.convolve(energy, np.ones(SPLIT_WINDOW_FRAMES), mode="valid")
        cut = len(self._frames) - len(recent) + int(window.argmin()) + SPLIT_WINDOW_FRAMES // 2
        rest = self._frames[cut:]
        self._frames = self._frames[:cut]
        return rest

    def push(self, packet: bytes) -> list[np.ndarray]:
        return [
            update.segment
            for update in self.push_streaming(packet)
            if update.segment is not None
        ]

    def push_streaming(self, packet: bytes) -> list[StreamingAudioUpdate]:
        """Return live audio batches and final VAD segments for one speaker."""
        updates: list[StreamingAudioUpdate] = []
        stream_frames: list[np.ndarray] = []
        started = False
        packet = self._packet_remainder + packet
        usable = len(packet) - (len(packet) % FRAME_BYTES)
        self._packet_remainder = packet[usable:]
        for offset in range(0, usable, FRAME_BYTES):
            stereo = np.frombuffer(packet[offset : offset + FRAME_BYTES], dtype=np.int16)
            if stereo.size != FRAME_SAMPLES * VOICE_CHANNELS:
                continue
            stereo = stereo.reshape(FRAME_SAMPLES, VOICE_CHANNELS).astype(np.int32)
            mono = ((stereo[:, 0] + stereo[:, 1]) // 2).astype(np.int16)
            try:
                speaking = self._vad.is_speech(mono.tobytes(), VOICE_RATE)
            except webrtcvad.Error:
                continue

            if speaking:
                if not self._active:
                    self._active = True
                    self._frames = list(self._pre_roll)
                    stream_frames.extend(self._pre_roll)
                    started = True
                self._frames.append(mono)
                stream_frames.append(mono)
                self._voiced += 1
                self._quiet = 0
                # Speech resumed, so an earlier prediction no longer covers the phrase.
                self._speculated = False
            elif self._active:
                self._frames.append(mono)
                stream_frames.append(mono)
                self._quiet += 1
                if (self._speculative and not self._speculated
                        and self._quiet == SPECULATIVE_SILENCE_FRAMES
                        and self._voiced >= MIN_UTTERANCE_FRAMES
                        and self._silence_needed() - self._quiet >= MIN_SPECULATIVE_REMAINING_FRAMES):
                    updates.append(StreamingAudioUpdate(
                        samples=self._to_16khz(stream_frames),
                        started=started,
                        speculative_segment=self._to_16khz(self._frames),
                    ))
                    self._speculated = True
                    stream_frames = []
                    started = False
                if self._quiet >= self._silence_needed():
                    speculation_valid = self._speculated
                    segment = self._finish()
                    updates.append(
                        StreamingAudioUpdate(
                            samples=self._to_16khz(stream_frames),
                            started=started,
                            ended=True,
                            segment=segment,
                            speculation_valid=speculation_valid and segment is not None,
                        )
                    )
                    stream_frames = []
                    started = False
            else:
                self._pre_roll.append(mono)

            if self._active and len(self._frames) >= MAX_UTTERANCE_FRAMES:
                # The streaming text already covers the frames that move to the next
                # phrase, so only split early when Whisper will redo the text.
                rest = self._split_long_phrase() if self._continuous and self._speculative else []
                segment = self._finish()
                updates.append(
                    StreamingAudioUpdate(
                        samples=self._to_16khz(stream_frames),
                        started=started,
                        ended=True,
                        segment=segment,
                    )
                )
                stream_frames = list(rest)
                started = bool(rest)
                if rest:
                    self._active = True
                    self._frames = rest
                    self._voiced = len(rest)
        if stream_frames:
            updates.append(
                StreamingAudioUpdate(
                    samples=self._to_16khz(stream_frames),
                    started=started,
                )
            )
        return updates

    @staticmethod
    def _to_16khz(frames: list[np.ndarray]) -> np.ndarray:
        if not frames:
            return np.empty(0, dtype=np.float32)
        mono_48k = np.concatenate(frames).astype(np.float32)
        mono_48k *= 1.0 / 32768.0
        return resample_poly(mono_48k, up=1, down=3).astype(np.float32, copy=False)

    def _finish(self) -> np.ndarray | None:
        frames = self._frames
        self._frames = []
        self._pre_roll.clear()
        if self._continuous and self._quiet:
            # The next word may begin before the detector reacts, so keep the pause.
            self._pre_roll.extend(frames[-self._quiet:])
        self._active = False
        voiced, self._voiced = self._voiced, 0
        self._quiet = 0
        self._speculated = False
        # Count voiced frames only: pre-roll and trailing silence are not speech.
        if voiced < MIN_UTTERANCE_FRAMES:
            return None
        return UtteranceSegmenter._to_16khz(frames)
