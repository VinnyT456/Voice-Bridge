"""Optional local SenseVoice recognizer for short live-caption previews."""

from __future__ import annotations

import logging
import threading
from pathlib import Path
from typing import Any

import numpy as np

from app.config import settings
from voice_translation import Recognition

logger = logging.getLogger(__name__)


class ShortRecognizer:
    def __init__(self, directory: Path | None = None) -> None:
        self.directory = directory or settings.sensevoice_model_dir
        self._lock = threading.Lock()
        self._recognizer: Any = None

    def available(self) -> bool:
        return all((self.directory / name).is_file() for name in ("model.int8.onnx", "tokens.txt"))

    def _load_locked(self) -> Any:
        if self._recognizer is None and self.available():
            import sherpa_onnx

            self._recognizer = sherpa_onnx.OfflineRecognizer.from_sense_voice(
                model=str(self.directory / "model.int8.onnx"),
                tokens=str(self.directory / "tokens.txt"),
                num_threads=4,
                language="auto",
                use_itn=True,
            )
        return self._recognizer

    def warmup(self) -> bool:
        with self._lock:
            try:
                return self._load_locked() is not None
            except Exception:
                logger.exception("Could not load the optional short speech recognizer")
                return False

    def reset(self) -> None:
        # Wait for any active decode before releasing the model.
        with self._lock:
            self._recognizer = None

    def recognize(self, samples: np.ndarray) -> Recognition | None:
        audio = np.asarray(samples, dtype=np.float32).reshape(-1)
        if not audio.size or not np.isfinite(audio).all():
            return None
        with self._lock:
            try:
                recognizer = self._load_locked()
                if recognizer is None:
                    return None
                stream = recognizer.create_stream()
                stream.accept_waveform(16_000, audio)
                recognizer.decode_stream(stream)
                result = stream.result
                language = str(result.lang).removeprefix("<|").removesuffix("|>")
                if language not in {"en", "zh"} or not result.text.strip():
                    return None
                return Recognition(text=result.text.strip(), language=language)
            except Exception:
                logger.exception("Optional short speech recognition failed")
                return None


short_recognizer = ShortRecognizer()
