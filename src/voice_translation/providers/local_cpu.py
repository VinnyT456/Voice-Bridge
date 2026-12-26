from __future__ import annotations

import math
import inspect
import os
import platform
import re
import threading
from collections import OrderedDict
from contextvars import ContextVar
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np

from voice_translation.types import AudioBuffer, AudioChunk, Recognition
from voice_translation.metrics import PipelineMetrics, timed_stage


def _short_clip_whisper_class() -> type:
    """Build the optional faster-whisper adapter only when Whisper is loaded."""
    from faster_whisper import WhisperModel
    from faster_whisper.audio import pad_or_trim

    try:
        detection_parameters = inspect.signature(WhisperModel.detect_language).parameters
        generation_parameters = inspect.signature(WhisperModel.generate_segments).parameters
    except (AttributeError, TypeError, ValueError):
        return WhisperModel
    if (
        "encoder_output" not in generation_parameters
        or not {"features", "vad_filter", "vad_parameters", "language_detection_segments",
                "language_detection_threshold"}.issubset(detection_parameters)
    ):
        return WhisperModel

    # Each transcribe call owns its state. Segment generation is lazy, so the
    # encoder output is passed directly to the generator before resetting it.
    state: ContextVar[dict[str, Any] | None] = ContextVar("short_whisper_state", default=None)

    class ShortClipWhisperModel(WhisperModel):
        def transcribe_short(self, *args: Any, **kwargs: Any) -> Any:
            token = state.set({})
            try:
                return self.transcribe(*args, **kwargs)
            finally:
                state.reset(token)

        def detect_language(
            self, audio=None, features=None, vad_filter=False, vad_parameters=None,
            language_detection_segments=1, language_detection_threshold=0.5,
        ):
            current = state.get()
            if (
                current is None
                or audio is not None
                or features is None
                or features.shape[-1] > self.feature_extractor.nb_max_frames
                or language_detection_segments != 1
            ):
                return super().detect_language(
                    audio=audio, features=features, vad_filter=vad_filter,
                    vad_parameters=vad_parameters,
                    language_detection_segments=language_detection_segments,
                    language_detection_threshold=language_detection_threshold,
                )

            # Match generate_segments' first window exactly so the same
            # encoder output can be used for language detection and decoding.
            encoded = self.encode(pad_or_trim(features[..., :-1]))
            results = self.model.detect_language(encoded)[0]
            probabilities = [(token[2:-2], probability) for token, probability in results]
            language, probability = probabilities[0]
            current["encoder_output"] = encoded
            return language, probability, probabilities

        def generate_segments(
            self, features, tokenizer, options, log_progress, encoder_output=None
        ):
            current = state.get()
            if current is not None and encoder_output is None:
                encoder_output = current.get("encoder_output")
            return super().generate_segments(
                features, tokenizer, options, log_progress, encoder_output
            )

    return ShortClipWhisperModel


@dataclass(frozen=True)
class LocalCPUConfig:
    whisper_model: str = "small"
    model_device: str = "auto"
    cpu_threads: int = 4
    pipeline_workers: int = 2
    whisper_beam_size: int = 2
    translation_beam_size: int = 2
    tts_provider: str = "auto"
    en_zh_dir: Path = Path("models/marian/en-zh-ct2")
    zh_en_dir: Path = Path("models/marian/zh-en-ct2")
    en_zh_id: str = "Helsinki-NLP/opus-mt-en-zh"
    zh_en_id: str = "Helsinki-NLP/opus-mt-zh-en"
    zh_en_engine: str = "quickmt"
    quickmt_zh_en_dir: Path = Path("models/quickmt/zh-en-ct2")
    quickmt_zh_en_id: str = "quickmt/quickmt-zh-en"
    quickmt_en_ru_dir: Path = Path("models/quickmt/en-ru-ct2")
    quickmt_en_ru_id: str = "quickmt/quickmt-en-ru"
    quickmt_ru_en_dir: Path = Path("models/quickmt/ru-en-ct2")
    quickmt_ru_en_id: str = "quickmt/quickmt-ru-en"
    tts_model_dir: Path = Path("models/tts/vits-melo-tts-zh_en")
    russian_tts_model_dir: Path = Path("models/tts/vits-piper-ru_RU-ruslan-medium")
    fast_tts_model_dir: Path = Path("models/tts/piper-en-zh")
    streaming_stt_model_dir: Path = Path(
        "models/asr/sherpa-onnx-x-asr-480ms-streaming-zipformer-transducer-zh-en-punct-int8-2026-06-05"
    )
    russian_streaming_stt_model_dir: Path = Path(
        "models/asr/sherpa-onnx-streaming-t-one-russian-2025-09-08"
    )
    gigaam_model_dir: Path = Path("models/asr/sherpa-onnx-nemo-transducer-punct-giga-am-v4-ru-en-2026-11-28")


# Whisper's own speech/no-speech estimate above which a segment is treated as noise.
NO_SPEECH_THRESHOLD = 0.6

TRANSDUCER_FILES = ("tokens.txt", "encoder.int8.onnx", "decoder.onnx", "joiner.int8.onnx")
GIGAAM_FILES = ("tokens.txt", "encoder.int8.onnx", "decoder.onnx", "joiner.onnx")


_FULLWIDTH = str.maketrans({
    "，": ",", "。": ".", "！": "!", "？": "?", "；": ";", "：": ":", "、": ",",
    "（": "(", "）": ")",
})


class LocalCPUModels:
    """Local Whisper, MarianMT/CTranslate2, and sherpa-onnx models."""

    TRANSLATION_CACHE_SIZE = 512
    SPEECH_CACHE_SIZE = 24

    def __init__(self, config: Any) -> None:
        self.config = config
        self.metrics = PipelineMetrics()
        self._whisper = None
        self._online_recognizer = None
        self._russian_online_recognizer = None
        self._gigaam = None
        self._online_provider: str | None = None
        self._online_streams: dict[str, Any] = {}
        self._online_stream_locks: dict[str, threading.Lock] = {}
        self._translators: dict[str, tuple[object, object]] = {}
        self._tts = None
        self._russian_tts = None
        self._fast_tts: dict[str, Any] = {}
        self._translation_cache: OrderedDict[tuple[int, str, str, str], str] = OrderedDict()
        self._glossary: dict[str, tuple[tuple[str, str], ...]] = {}
        self._glossary_enabled = True
        self._glossary_revision = 0
        self._speech_cache: OrderedDict[tuple[str, str], AudioBuffer] = OrderedDict()
        self._resolved_device: str | None = None
        self._resolved_compute_type: str | None = None
        self._active_tts_provider: str | None = None
        self._stt_available_cache: bool | None = None
        self._available_devices_cache: set[str] | None = None
        self._locks = {
            "device": threading.Lock(),
            "availability": threading.Lock(),
            "whisper": threading.Lock(),
            "online": threading.Lock(),
            "gigaam": threading.Lock(),
            "online_decode": threading.Lock(),
            "online_streams": threading.Lock(),
            "translation": threading.Lock(),
            "translation_cache": threading.Lock(),
            "speech_cache": threading.Lock(),
            "tts": threading.Lock(),
            "tts_generate": threading.Lock(),
        }

    def status(self) -> dict[str, Any]:
        stt_status = (
            "ready after first use"
            if self._whisper
            else "downloaded; loads on first speech"
            if self._stt_model_available()
            else "download required"
        )
        return {
            "stt": stt_status,
            "streaming_stt": (
                "ready"
                if self._online_recognizer
                else "downloaded; loads on startup"
                if self._streaming_stt_model_available()
                else "download required"
            ),
            "translation_en_zh": (
                "ready"
                if self._translation_model_ready(self.config.en_zh_dir)
                else "prepare model"
            ),
            "translation_zh_en": (
                "ready"
                if self._zh_en_model_ready()
                else "prepare model"
            ),
            "translation_en_ru": (
                "ready"
                if self._quickmt_model_ready(self.config.quickmt_en_ru_dir)
                else "download required"
            ),
            "translation_ru_en": (
                "ready"
                if self._quickmt_model_ready(self.config.quickmt_ru_en_dir)
                else "download required"
            ),
            "russian_streaming_stt": (
                "ready"
                if self._russian_online_recognizer
                else "downloaded; loads on startup"
                if self._russian_streaming_stt_model_available()
                else "download required"
            ),
            "gigaam": (
                "ready"
                if self._gigaam
                else "downloaded; loads on startup"
                if self.can_recognize_quickly()
                else "download required"
            ),
            # "tts" says whether English and Chinese can be spoken by either voice.
            "tts": (
                "ready"
                if self._tts or self._fast_tts
                else "model files missing"
                if not (self._tts_paths_exist() or self._fast_tts_paths_exist("en"))
                else "loads on first speech"
            ),
            "tts_fast": (
                "ready"
                if len(self._fast_tts) == 2
                else "model files missing"
                if not (self._fast_tts_paths_exist("en") and self._fast_tts_paths_exist("zh"))
                else "loads on first speech"
            ),
            "tts_ru": (
                "ready"
                if self._russian_tts
                else "model files missing"
                if not self._russian_tts_paths_exist()
                else "loads on first speech"
            ),
            "requested_device": getattr(self.config, "model_device", "cpu"),
            "available_devices": sorted(self._available_devices()),
            "cpu_threads": int(getattr(self.config, "cpu_threads", 4)),
            "cpu_thread_limit": max(1, min(256, os.cpu_count() or 4)),
            "whisper_beam_size": int(getattr(self.config, "whisper_beam_size", 2)),
            "translation_beam_size": int(getattr(self.config, "translation_beam_size", 2)),
            "active_device": self._resolved_device or "not initialized",
            "active_compute_type": self._resolved_compute_type or "not initialized",
            "streaming_stt_provider": self._online_provider or self._streaming_provider(),
            "tts_provider": self._active_tts_provider
            or str(getattr(self.config, "tts_provider", "auto")),
            "pipeline_workers": str(max(1, getattr(self.config, "pipeline_workers", 1))),
            "pipeline_metrics": self.metrics.snapshot(),
        }

    def _stt_model_available(self) -> bool:
        if self._whisper is not None:
            return True
        if self._stt_available_cache is not None:
            return self._stt_available_cache

        model_path = Path(str(self.config.whisper_model)).expanduser()
        if model_path.is_dir() and (model_path / "model.bin").is_file():
            self._stt_available_cache = True
            return True

        try:
            from faster_whisper.utils import download_model

            download_model(str(self.config.whisper_model), local_files_only=True)
        except Exception:
            self._stt_available_cache = False
        else:
            self._stt_available_cache = True
        return self._stt_available_cache

    def _streaming_stt_model_available(self) -> bool:
        model_dir = Path(self.config.streaming_stt_model_dir)
        return all(
            (model_dir / filename).is_file()
            for filename in TRANSDUCER_FILES
        )

    def _russian_streaming_stt_model_available(self) -> bool:
        model_dir = Path(self.config.russian_streaming_stt_model_dir)
        return all((model_dir / filename).is_file() for filename in ("model.onnx", "tokens.txt"))

    def _streaming_provider(self) -> str:
        requested = str(getattr(self.config, "model_device", "auto")).lower()
        if requested == "auto":
            requested = self._resolved_device or "auto"
        return {"mps": "cpu", "cuda": "cuda", "cpu": "cpu"}.get(
            requested, "automatic"
        )

    def download_stt(self) -> str:
        """Download the configured Whisper model into faster-whisper's local cache."""
        with self._locks["whisper"]:
            from faster_whisper.utils import download_model

            configured = str(self.config.whisper_model)
            local_path = Path(configured).expanduser()
            if local_path.is_dir() and (local_path / "model.bin").is_file():
                model_path = local_path
            else:
                try:
                    model_path = download_model(configured, local_files_only=True)
                except Exception:
                    if local_path.is_absolute() or configured.startswith(("./", "../")):
                        raise RuntimeError(f"Whisper model directory is missing: {local_path}")
                    model_path = download_model(configured)
            self._stt_available_cache = True
            return str(model_path)

    def _available_devices(self) -> set[str]:
        if self._available_devices_cache is not None:
            return self._available_devices_cache.copy()
        with self._locks["availability"]:
            if self._available_devices_cache is None:
                import ctranslate2

                available = {"cpu"}
                try:
                    if ctranslate2.get_cuda_device_count() > 0:
                        available.add("cuda")
                except (RuntimeError, ValueError):
                    pass
                is_apple_silicon = (
                    platform.system() == "Darwin"
                    and platform.machine().lower() in {"arm64", "aarch64"}
                )
                if is_apple_silicon:
                    try:
                        if ctranslate2.get_supported_compute_types("mps"):
                            available.add("mps")
                    except (RuntimeError, ValueError):
                        pass
                self._available_devices_cache = available
            return self._available_devices_cache.copy()

    def set_device(self, requested: str) -> None:
        """Select a compute device and discard models loaded for the old device."""
        requested = requested.strip().lower()
        if requested not in {"auto", "cpu", "mps", "cuda"}:
            raise ValueError("Choose automatic selection, CPU, Apple MPS, or CUDA.")
        available = self._available_devices()
        if requested != "auto" and requested not in available:
            choices = ", ".join(sorted(available))
            raise ValueError(
                f"{requested.upper()} is unavailable in this environment. "
                f"Available devices: {choices}."
            )
        if requested == getattr(self.config, "model_device", "cpu"):
            return

        self.config = replace(self.config, model_device=requested)
        self._discard_loaded_models()

    def set_runtime_settings(
        self,
        *,
        cpu_threads: int,
        whisper_beam_size: int,
        translation_beam_size: int,
    ) -> None:
        """Update inference controls, reloading weights only when thread counts change."""
        if not 1 <= cpu_threads <= 256:
            raise ValueError("CPU threads must be between 1 and 256.")
        if not 1 <= whisper_beam_size <= 5:
            raise ValueError("Recognition quality must be between 1 and 5.")
        if not 1 <= translation_beam_size <= 4:
            raise ValueError("Translation quality must be between 1 and 4.")
        values = {
            "cpu_threads": cpu_threads,
            "whisper_beam_size": whisper_beam_size,
            "translation_beam_size": translation_beam_size,
        }
        if all(getattr(self.config, key) == value for key, value in values.items()):
            return
        threads_changed = self.config.cpu_threads != cpu_threads
        translation_changed = self.config.translation_beam_size != translation_beam_size
        self.config = replace(self.config, **values)
        if threads_changed:
            self._discard_loaded_models()
        elif translation_changed:
            # Translation results depend on the decoding beam, but model weights do not.
            with self._locks["translation_cache"]:
                self._translation_cache.clear()

    def _discard_loaded_models(self) -> None:
        # Settings changes are only accepted while inference is idle.
        self._resolved_device = None
        self._resolved_compute_type = None
        self._whisper = None
        self._online_recognizer = None
        self._russian_online_recognizer = None
        self._gigaam = None
        self._online_provider = None
        self.reset_streams()
        self._translators.clear()
        self._tts = None
        self._russian_tts = None
        self._fast_tts: dict[str, Any] = {}
        self._active_tts_provider = None
        with self._locks["translation_cache"]:
            self._translation_cache.clear()
        with self._locks["speech_cache"]:
            self._speech_cache.clear()

    def discard_loaded_models(self) -> None:
        """Release loaded weights and caches while inference is idle."""
        self._discard_loaded_models()

    def _device(self) -> str:
        if self._resolved_device is not None:
            return self._resolved_device
        with self._locks["device"]:
            if self._resolved_device is not None:
                return self._resolved_device
            requested = str(getattr(self.config, "model_device", "cpu")).lower()
            available = self._available_devices()
            if requested == "auto":
                for candidate in ("cuda", "mps", "cpu"):
                    if candidate in available:
                        self._resolved_device = candidate
                        break
            elif requested in available:
                self._resolved_device = requested
            else:
                choices = ", ".join(sorted(available))
                raise RuntimeError(
                    f"MODEL_DEVICE={requested!r} is unavailable in this environment. "
                    f"Available CTranslate2 devices: {choices}."
                )
            return self._resolved_device

    def _compute_type(self) -> str:
        if self._resolved_compute_type is None:
            import ctranslate2

            device = self._device()
            supported = set(ctranslate2.get_supported_compute_types(device))
            preferences = {
                "cpu": ("int8", "int8_float32", "float32"),
                "cuda": ("int8_float16", "float16", "int8", "float32"),
                "mps": ("float16", "float32"),
            }
            self._resolved_compute_type = next(
                (kind for kind in preferences[device] if kind in supported),
                "default",
            )
        return self._resolved_compute_type

    def _threads_per_worker(self) -> int:
        workers = max(1, int(getattr(self.config, "pipeline_workers", 1)))
        return max(1, int(self.config.cpu_threads) // workers)

    def _search_width(self, setting: str) -> int:
        """Return the beam size to decode with.

        On Apple MPS, CTranslate2 decodes widths 2 and 3 several times slower than
        width 4, which is also at least as accurate, so use 4 instead.
        """
        width = max(1, int(getattr(self.config, setting, 2)))
        return 4 if width in {2, 3} and self._device() == "mps" else width

    def _uses_quickmt(self, pair: str) -> bool:
        return pair in {"en-ru", "ru-en"} or (
            pair == "zh-en"
            and getattr(self.config, "zh_en_engine", "opus-mt") == "quickmt"
        )

    def _translation_width(self, pair: str) -> int:
        """Return the beam size for one translation direction.

        The QuickMT models scored the same with greedy search as with a wider beam,
        in about a third of the time on MPS. The OPUS-MT models follow the setting:
        English to Chinese loses some accuracy and Chinese to English is untested.
        """
        return 1 if self._uses_quickmt(pair) else self._search_width("translation_beam_size")

    def _requested_tts_provider(self) -> str:
        requested = str(getattr(self.config, "tts_provider", "auto")).lower()
        if requested == "auto":
            # CoreML is no faster for these voices and some fail in it.
            return "cuda" if self._device() == "cuda" else "cpu"
        return {"mps": "coreml"}.get(requested, requested)

    @staticmethod
    def _translation_model_ready(model_dir: Path) -> bool:
        return all(
            (model_dir / filename).exists()
            for filename in (
                "model.bin",
                "config.json",
                "source.spm",
                "target.spm",
                "vocab.json",
            )
        )

    def _zh_en_model_ready(self) -> bool:
        if getattr(self.config, "zh_en_engine", "opus-mt") == "quickmt":
            return self._quickmt_model_ready(self.config.quickmt_zh_en_dir)
        return self._translation_model_ready(Path(self.config.zh_en_dir))

    @staticmethod
    def _quickmt_model_ready(model_dir: Path) -> bool:
        model_dir = Path(model_dir)
        return all(
            (model_dir / filename).is_file()
            for filename in (
                "model.bin",
                "config.json",
                "src.spm.model",
                "tgt.spm.model",
                "source_vocabulary.json",
                "target_vocabulary.json",
            )
        )

    def _tts_paths_exist(self) -> bool:
        return all(
            (self.config.tts_model_dir / name).exists()
            for name in ("model.onnx", "lexicon.txt", "tokens.txt")
        )

    def _russian_tts_paths_exist(self) -> bool:
        model_dir = Path(self.config.russian_tts_model_dir)
        return all(
            (model_dir / name).exists()
            for name in ("ru_RU-ruslan-medium.onnx", "tokens.txt", "espeak-ng-data")
        )

    FAST_VOICES = {"en": "en_US-ljspeech-medium.onnx", "zh": "zh_CN-chaowen-medium.onnx"}

    def _fast_tts_paths_exist(self, language: str) -> bool:
        model_dir = Path(self.config.fast_tts_model_dir) / language
        phonemes = "espeak-ng-data" if language == "en" else "lexicon.txt"
        return all(
            (model_dir / name).exists()
            for name in (self.FAST_VOICES[language], "tokens.txt", phonemes)
        )

    def _voice_for(self, language: str, text: str = "") -> str:
        """Name the voice that should speak this text: fast-en, fast-zh, melo or ru."""
        if language == "ru":
            return "ru"
        if language not in self.FAST_VOICES or not self._fast_tts_paths_exist(language):
            return "melo"
        # The fast Chinese voice skips English words; the Melo voice reads both.
        if language == "zh" and re.search(r"[A-Za-z]", text) and self._tts_paths_exist():
            return "melo"
        return f"fast-{language}"

    def _get_fast_tts(self, language: str) -> Any:
        if language not in self._fast_tts:
            with self._locks["tts"]:
                if language not in self._fast_tts:
                    import sherpa_onnx

                    model_dir = Path(self.config.fast_tts_model_dir) / language
                    options = {
                        "model": str(model_dir / self.FAST_VOICES[language]),
                        "tokens": str(model_dir / "tokens.txt"),
                    }
                    if language == "en":
                        options["data_dir"] = str(model_dir / "espeak-ng-data")
                    else:
                        options["lexicon"] = str(model_dir / "lexicon.txt")
                    # Piper voices can crash the process in CoreML, so they stay
                    # off it.
                    provider = "cuda" if self._requested_tts_provider() == "cuda" else "cpu"
                    config = sherpa_onnx.OfflineTtsConfig(
                        model=sherpa_onnx.OfflineTtsModelConfig(
                            vits=sherpa_onnx.OfflineTtsVitsModelConfig(**options),
                            provider=provider,
                            num_threads=max(1, min(4, int(self.config.cpu_threads))),
                        ),
                        rule_fsts=",".join(
                            str(path)
                            for name in ("phone.fst", "date.fst", "number.fst")
                            if (path := model_dir / name).exists()
                        ),
                        max_num_sentences=1,
                    )
                    if not config.validate():
                        raise RuntimeError("The fast voice configuration is invalid.")
                    self._fast_tts[language] = sherpa_onnx.OfflineTts(config)
                    self._active_tts_provider = provider
        return self._fast_tts[language]

    def can_refine(self) -> bool:
        """Whether the optional local Whisper accuracy pass is available."""
        return self._stt_model_available()

    def can_synthesize(self, language: str) -> bool:
        """Whether the optional local voice is available for this language."""
        if language == "ru":
            return self._russian_tts is not None or self._russian_tts_paths_exist()
        return (self._tts is not None or language in self._fast_tts
                or self._tts_paths_exist()
                or (language in self.FAST_VOICES and self._fast_tts_paths_exist(language)))

    def _build_tts(self, provider: str, language: str = "en") -> Any:
        import sherpa_onnx

        is_russian = language == "ru"
        model_dir = Path(
            self.config.russian_tts_model_dir
            if is_russian
            else self.config.tts_model_dir
        )
        vits_options = (
            {
                "model": str(model_dir / "ru_RU-ruslan-medium.onnx"),
                "tokens": str(model_dir / "tokens.txt"),
                "data_dir": str(model_dir / "espeak-ng-data"),
            }
            if is_russian
            else {
                "model": str(model_dir / "model.onnx"),
                "lexicon": str(model_dir / "lexicon.txt"),
                "tokens": str(model_dir / "tokens.txt"),
            }
        )
        threads = self._threads_per_worker()
        if provider == "cpu":
            # Generation is serialized, so the active CPU voice can use more
            # threads without competing with another TTS generation.
            threads = max(threads, min(6, int(getattr(self.config, "cpu_threads", 4))))
        config = sherpa_onnx.OfflineTtsConfig(
            model=sherpa_onnx.OfflineTtsModelConfig(
                vits=sherpa_onnx.OfflineTtsVitsModelConfig(**vits_options),
                provider=provider,
                num_threads=threads,
            ),
            rule_fsts=",".join(
                str(path)
                for path in (model_dir / "date.fst", model_dir / "number.fst")
                if not is_russian and path.exists()
            ),
            max_num_sentences=1,
        )
        if not config.validate():
            raise RuntimeError("The sherpa-onnx TTS model configuration is invalid.")
        return sherpa_onnx.OfflineTts(config)

    def _get_whisper(self) -> Any:
        if self._whisper is None:
            with self._locks["whisper"]:
                if self._whisper is None:
                    whisper_class = _short_clip_whisper_class()
                    self._whisper = whisper_class(
                        self.config.whisper_model,
                        device=self._device(),
                        compute_type=self._compute_type(),
                        cpu_threads=self._threads_per_worker(),
                        num_workers=max(1, getattr(self.config, "pipeline_workers", 1)),
                        local_files_only=True,
                    )
                    self._stt_available_cache = True
        return self._whisper

    def _get_online_recognizer(self) -> Any:
        if self._online_recognizer is None:
            with self._locks["online"]:
                if self._online_recognizer is None:
                    if not self._streaming_stt_model_available():
                        raise RuntimeError(
                            "The streaming speech model is missing. Prepare speech first."
                        )
                    import sherpa_onnx

                    model_dir = Path(self.config.streaming_stt_model_dir)
                    # The CPU is fast enough for the quantized model on every platform.
                    self._online_recognizer = sherpa_onnx.OnlineRecognizer.from_transducer(
                        tokens=str(model_dir / "tokens.txt"),
                        encoder=str(model_dir / "encoder.int8.onnx"),
                        decoder=str(model_dir / "decoder.onnx"),
                        joiner=str(model_dir / "joiner.int8.onnx"),
                        num_threads=self._threads_per_worker(),
                        decoding_method="greedy_search",
                        provider="cpu",
                    )
                    self._online_provider = "cpu"
        return self._online_recognizer

    def _get_russian_online_recognizer(self) -> Any:
        if self._russian_online_recognizer is None:
            with self._locks["online"]:
                if self._russian_online_recognizer is None:
                    if not self._russian_streaming_stt_model_available():
                        raise RuntimeError(
                            "The Russian live speech model is missing. Prepare Russian speech first."
                        )
                    import sherpa_onnx

                    model_dir = Path(self.config.russian_streaming_stt_model_dir)
                    device = self._device()
                    # CoreML loads this model but fails while decoding.
                    provider = {"mps": "cpu", "cuda": "cuda", "cpu": "cpu"}[device]

                    def create_recognizer(selected_provider: str) -> Any:
                        return sherpa_onnx.OnlineRecognizer.from_t_one_ctc(
                            tokens=str(model_dir / "tokens.txt"),
                            model=str(model_dir / "model.onnx"),
                            num_threads=self._threads_per_worker(),
                            sample_rate=8_000,
                            feature_dim=80,
                            decoding_method="greedy_search",
                            provider=selected_provider,
                        )

                    try:
                        self._russian_online_recognizer = create_recognizer(provider)
                        self._online_provider = provider
                    except Exception:
                        if provider == "cpu":
                            raise
                        print(
                            f"sherpa-onnx provider {provider!r} is unavailable for Russian; "
                            "using CPU for live recognition."
                        )
                        self._russian_online_recognizer = create_recognizer("cpu")
                        self._online_provider = f"cpu (fallback from {provider})"
        return self._russian_online_recognizer

    def can_recognize_quickly(self) -> bool:
        """Whether the English and Russian caption model is installed."""
        model_dir = getattr(self.config, "gigaam_model_dir", None)
        return self._gigaam is not None or (
            model_dir is not None
            and all((Path(model_dir) / name).is_file() for name in GIGAAM_FILES)
        )

    def _get_gigaam(self) -> Any:
        if self._gigaam is None:
            with self._locks["gigaam"]:
                if self._gigaam is None:
                    import sherpa_onnx

                    model_dir = Path(self.config.gigaam_model_dir)
                    self._gigaam = sherpa_onnx.OfflineRecognizer.from_transducer(
                        tokens=str(model_dir / "tokens.txt"),
                        encoder=str(model_dir / "encoder.int8.onnx"),
                        decoder=str(model_dir / "decoder.onnx"),
                        joiner=str(model_dir / "joiner.onnx"),
                        num_threads=max(1, min(4, int(self.config.cpu_threads))),
                        model_type="nemo_transducer",
                    )
        return self._gigaam

    @timed_stage("quick_recognition")
    def recognize_quickly(self, samples: np.ndarray) -> Recognition:
        """Transcribe a finished 16 kHz English or Russian phrase with GigaAM."""
        recognizer = self._get_gigaam()
        stream = recognizer.create_stream()
        stream.accept_waveform(16_000, np.asarray(samples, dtype=np.float32))
        recognizer.decode_stream(stream)
        text = stream.result.text.strip()
        return Recognition(text=text, language=self._language_hint(text))

    @staticmethod
    def _language_hint(text: str) -> str:
        han = sum("\u4e00" <= character <= "\u9fff" for character in text)
        cyrillic = sum("\u0400" <= character <= "\u04ff" for character in text)
        latin = sum(character.isascii() and character.isalpha() for character in text)
        if cyrillic > max(han, latin):
            return "ru"
        return "zh" if han > latin else "en"

    @timed_stage("streaming_recognition")
    def recognize_stream(
        self,
        speaker_id: str,
        audio: np.ndarray,
        *,
        started: bool = False,
        ended: bool = False,
        language_hint: str | None = None,
    ) -> Recognition:
        """Decode one speaker's 16 kHz audio incrementally and return its latest text."""
        russian = language_hint == "ru"
        recognizer = (
            self._get_russian_online_recognizer()
            if russian
            else self._get_online_recognizer()
        )
        with self._locks["online_streams"]:
            lock = self._online_stream_locks.setdefault(speaker_id, threading.Lock())
        with lock:
            stream = self._online_streams.get(speaker_id)
            if started or stream is None:
                stream = recognizer.create_stream()
                self._online_streams[speaker_id] = stream
            if audio.size:
                samples = np.asarray(audio, dtype=np.float32)
                sample_rate = 16_000
                if russian:
                    from scipy.signal import resample_poly

                    samples = resample_poly(samples, up=1, down=2).astype(
                        np.float32, copy=False
                    )
                    sample_rate = 8_000
                stream.accept_waveform(sample_rate, samples)
            if ended:
                stream.input_finished()
            with self._locks["online_decode"]:
                while recognizer.is_ready(stream):
                    recognizer.decode_stream(stream)
                result = (
                    recognizer.get_result_all(stream)
                    if ended
                    else recognizer.get_result(stream)
                )
            text = (result if isinstance(result, str) else str(result.text)).strip()
            if ended:
                self._online_streams.pop(speaker_id, None)
            return Recognition(text=text, language="ru" if russian else self._language_hint(text))

    def reset_streams(self, speaker_id: str | None = None) -> None:
        """Drop per-speaker decoder state when the voice session ends."""
        with self._locks["online_streams"]:
            speakers = (
                [speaker_id]
                if speaker_id is not None
                else list(self._online_stream_locks)
            )
            locks = [
                self._online_stream_locks[speaker]
                for speaker in speakers
                if speaker in self._online_stream_locks
            ]
        for lock in locks:
            lock.acquire()
        try:
            with self._locks["online_streams"]:
                for speaker in speakers:
                    self._online_streams.pop(speaker, None)
                    self._online_stream_locks.pop(speaker, None)
        finally:
            for lock in reversed(locks):
                lock.release()

    def _get_translator(self, pair: str) -> tuple[Any, ...]:
        if pair not in {"en-zh", "zh-en", "en-ru", "ru-en"}:
            raise ValueError(f"Unsupported translation pair: {pair}")
        quickmt_dirs = {
            "zh-en": Path(self.config.quickmt_zh_en_dir),
            "en-ru": Path(self.config.quickmt_en_ru_dir),
            "ru-en": Path(self.config.quickmt_ru_en_dir),
        }
        uses_quickmt = pair in {"en-ru", "ru-en"} or (
            pair == "zh-en"
            and getattr(self.config, "zh_en_engine", "opus-mt") == "quickmt"
        )
        if uses_quickmt:
            model_dir = quickmt_dirs[pair]
            if not self._quickmt_model_ready(model_dir):
                raise RuntimeError(
                    f"Missing QuickMT model for {pair}. Use Prepare speech to download it."
                )
            if pair not in self._translators:
                with self._locks["translation"]:
                    if pair not in self._translators:
                        import ctranslate2
                        import sentencepiece as spm

                        source_tokenizer = spm.SentencePieceProcessor(
                            model_file=str(model_dir / "src.spm.model")
                        )
                        target_tokenizer = spm.SentencePieceProcessor(
                            model_file=str(model_dir / "tgt.spm.model")
                        )
                        translator = ctranslate2.Translator(
                            str(model_dir),
                            device=self._device(),
                            compute_type=self._compute_type(),
                            inter_threads=max(
                                1, getattr(self.config, "pipeline_workers", 1)
                            ),
                            intra_threads=self._threads_per_worker(),
                        )
                        self._translators[pair] = (
                            source_tokenizer,
                            target_tokenizer,
                            translator,
                        )
            return self._translators[pair]

        model_dir = self.config.en_zh_dir if pair == "en-zh" else self.config.zh_en_dir
        if not self._translation_model_ready(model_dir):
            raise RuntimeError(
                f"Missing int8 translation model at {model_dir}. "
                "Run `uv run --extra desktop --extra local-cpu --extra convert "
                "python scripts/download_marian_models.py`."
            )
        if pair not in self._translators:
            with self._locks["translation"]:
                if pair not in self._translators:
                    import ctranslate2
                    from transformers import MarianTokenizer

                    tokenizer = MarianTokenizer.from_pretrained(
                        str(model_dir), local_files_only=True
                    )
                    translator = ctranslate2.Translator(
                        str(model_dir),
                        device=self._device(),
                        compute_type=self._compute_type(),
                        inter_threads=max(1, getattr(self.config, "pipeline_workers", 1)),
                        intra_threads=self._threads_per_worker(),
                    )
                    self._translators[pair] = (tokenizer, translator)
        return self._translators[pair]

    def _get_tts(self, language: str = "en") -> Any:
        is_russian = language == "ru"
        current_tts = self._russian_tts if is_russian else self._tts
        if current_tts is None:
            with self._locks["tts"]:
                current_tts = self._russian_tts if is_russian else self._tts
                if current_tts is None:
                    paths_exist = (
                        self._russian_tts_paths_exist()
                        if is_russian
                        else self._tts_paths_exist()
                    )
                    if not paths_exist:
                        model_dir = (
                            self.config.russian_tts_model_dir
                            if is_russian
                            else self.config.tts_model_dir
                        )
                        raise RuntimeError(
                            f"Missing {language} sherpa-onnx TTS files in {model_dir}. "
                            "Use Prepare speech in the app to download them."
                        )
                    provider = self._requested_tts_provider()
                    if is_russian and provider == "coreml":
                        # The Piper voice crashes the process in CoreML on full sentences.
                        provider = "cpu"
                    try:
                        current_tts = self._build_tts(provider, language)
                        self._active_tts_provider = provider
                    except Exception as exc:
                        if (
                            getattr(self.config, "tts_provider", "auto") != "auto"
                            or provider == "cpu"
                        ):
                            raise RuntimeError(
                                f"Could not initialize sherpa-onnx TTS with provider "
                                f"{provider!r}. Install a matching sherpa-onnx build or set "
                                "TTS_PROVIDER=cpu."
                            ) from exc
                        print(
                            f"sherpa-onnx provider {provider!r} is unavailable; "
                            "falling back to CPU TTS. Set TTS_PROVIDER=cpu to silence this."
                        )
                        current_tts = self._build_tts("cpu", language)
                        self._active_tts_provider = f"cpu (fallback from {provider})"
                    if is_russian:
                        self._russian_tts = current_tts
                    else:
                        self._tts = current_tts
        return current_tts

    def warmup(
        self,
        direction: str = "both",
        *,
        whisper_refinement: bool = True,
        speech_output: bool = True,
    ) -> None:
        """Load model weights before the first spoken phrase needs them."""
        if direction not in {"both", "en", "zh", "en-ru", "ru-en"}:
            raise ValueError("Choose a supported translation direction.")
        if whisper_refinement and self.can_refine():
            self._get_whisper()
        if whisper_refinement and direction != "en" and self.can_recognize_quickly():
            self._get_gigaam()
        if direction == "ru-en":
            self._get_russian_online_recognizer()
        else:
            self._get_online_recognizer()
        if direction in {"both", "zh"}:
            self._warm_translation("en-zh")
        if direction in {"both", "en"}:
            self._warm_translation("zh-en")
        if speech_output and direction != "en-ru" and self.can_synthesize("en"):
            spoken = {"en": ("zh",), "zh": ("en",), "ru-en": ("en",)}.get(direction, ("en", "zh"))
            for language in spoken:
                if self._voice_for(language) == "melo":
                    self._get_tts().generate("Hello.")
                else:
                    self._get_fast_tts(language).generate("Hello." if language == "en" else "你好。")
            # Load the voice for mixed Chinese and English now, not mid-conversation.
            if "zh" in spoken and self._voice_for("zh") != "melo" and self._tts_paths_exist():
                self._get_tts().generate("你好。")
        if direction == "en-ru":
            self._warm_translation("en-ru")
            if speech_output and self.can_synthesize("ru"):
                self._get_tts("ru").generate("Привет.")
        elif direction == "ru-en":
            self._warm_translation("ru-en")

    def _warm_translation(self, pair: str) -> None:
        """Run one throwaway translation so the first real phrase is not the slow one."""
        self._get_translator(pair)
        if pair in self._translators:
            sample = {"en": "Hello.", "zh": "你好。", "ru": "Привет."}[pair.split("-")[0]]
            self._translate_plain(sample, pair)

    def recognize(
        self, chunk: AudioChunk, *, language_hint: str | None = None
    ) -> Recognition:
        return self._recognize(chunk, language_hint=language_hint, live=False)

    def recognize_live(
        self, chunk: AudioChunk, *, language_hint: str | None = None
    ) -> Recognition:
        return self._recognize(chunk, language_hint=language_hint, live=True)

    @timed_stage("recognition")
    def _recognize(
        self, chunk: AudioChunk, *, language_hint: str | None, live: bool
    ) -> Recognition:
        if not chunk.samples.size:
            return Recognition(text="", language="")
        whisper = self._get_whisper()
        audio = chunk.samples
        if chunk.sample_rate != 16_000:
            from scipy.signal import resample_poly

            divisor = math.gcd(16_000, chunk.sample_rate)
            audio = resample_poly(
                audio,
                up=16_000 // divisor,
                down=chunk.sample_rate // divisor,
            ).astype(np.float32)
        # The caller supplies a hint only for a confirmed one-way direction.
        # Bilingual sessions leave it unset for independent detection.
        language = language_hint if language_hint in {"en", "zh", "ru"} else None
        hotwords = self._whisper_hotwords(language)
        # Reuse the detection encoder only for bounded live clips. Hinted
        # languages and other callers retain the standard transcription path.
        transcribe = (
            whisper.transcribe_short
            if live and language is None and audio.size <= 30 * 16_000
            and callable(getattr(whisper, "transcribe_short", None))
            else whisper.transcribe
        )
        segments, info = transcribe(
            audio,
            beam_size=self._search_width("whisper_beam_size"),
            language=language,
            hotwords=hotwords,
            vad_filter=False,
            condition_on_previous_text=False,
            # Noise can loop through every fallback temperature for a minute or
            # more, so bound both the retries and the length of each attempt.
            temperature=(0.0, 0.4),
            max_new_tokens=min(200, int(audio.size / 16_000 * 10) + 20),
        )
        segments = list(segments)
        heard = [s for s in segments
                 if getattr(s, "no_speech_prob", 0.0) <= NO_SPEECH_THRESHOLD]
        if segments and not heard:
            return Recognition(text="", language=info.language, no_speech=True)
        segments = heard
        text = " ".join(segment.text.strip() for segment in segments).strip()
        scores = [segment.avg_logprob for segment in segments]
        confidence_hint = float(np.mean(scores)) if scores else None
        return Recognition(text=text, language=info.language, confidence_hint=confidence_hint)

    def _whisper_hotwords(self, language: str | None) -> str | None:
        """Bias Whisper toward source terms the user added to their glossary."""
        with self._locks["translation_cache"]:
            if not self._glossary_enabled:
                return None
            terms: list[str] = []
            seen: set[str] = set()
            for pair, entries in self._glossary.items():
                if language is not None and not pair.startswith(f"{language}-"):
                    continue
                for source, _ in entries:
                    normalized = source.casefold()
                    if normalized in seen:
                        continue
                    if terms and sum(len(term) + 2 for term in terms) + len(source) > 500:
                        return ", ".join(terms)
                    seen.add(normalized)
                    terms.append(source)
                    if len(terms) == 32:
                        return ", ".join(terms)
            return ", ".join(terms) or None

    @timed_stage("translation")
    def translate(self, text: str, source_language: str, target_language: str) -> str:
        normalized_text = " ".join(text.split())
        with self._locks["translation_cache"]:
            glossary_revision = self._glossary_revision
            cache_key = (
                glossary_revision,
                source_language,
                target_language,
                normalized_text,
            )
            cached = self._translation_cache.get(cache_key)
            if cached is not None:
                self._translation_cache.move_to_end(cache_key)
                return cached
            glossary_terms = (
                self._glossary.get(f"{source_language}-{target_language}", ())
                if self._glossary_enabled
                else ()
            )

        pair = f"{source_language}-{target_language}"
        if glossary_terms:
            translated = self._translate_with_glossary(
                normalized_text, pair, glossary_terms
            )
        else:
            translated = self._translate_plain(normalized_text, pair)
        with self._locks["translation_cache"]:
            self._translation_cache[cache_key] = translated
            self._translation_cache.move_to_end(cache_key)
            while len(self._translation_cache) > self.TRANSLATION_CACHE_SIZE:
                self._translation_cache.popitem(last=False)
        return translated

    def set_glossary(self, entries: list[dict[str, str]], enabled: bool = True) -> None:
        """Replace the in-memory glossary used for exact term matches."""
        grouped: dict[str, list[tuple[str, str]]] = {}
        for entry in entries:
            if not isinstance(entry, dict):
                continue
            source_language = str(entry.get("source_language", "")).strip().lower()
            target_language = str(entry.get("target_language", "")).strip().lower()
            source_term = " ".join(str(entry.get("source_term", "")).split())
            target_term = " ".join(str(entry.get("target_term", "")).split())
            if (
                source_language not in {"en", "zh", "ru"}
                or target_language not in {"en", "zh", "ru"}
                or source_language == target_language
                or not source_term
                or not target_term
            ):
                continue
            grouped.setdefault(f"{source_language}-{target_language}", []).append(
                (source_term, target_term)
            )
        glossary = {
            pair: tuple(sorted(terms, key=lambda item: len(item[0]), reverse=True))
            for pair, terms in grouped.items()
        }
        with self._locks["translation_cache"]:
            self._glossary = glossary
            self._glossary_enabled = bool(enabled)
            self._glossary_revision += 1
            self._translation_cache.clear()

    def _translate_with_glossary(
        self,
        text: str,
        pair: str,
        terms: tuple[tuple[str, str], ...],
    ) -> str:
        replacements = {source.casefold(): target for source, target in terms}
        alternatives = "|".join(
            re.escape(source).replace(r"\ ", r"\s+")
            for source, _ in terms
        )
        source_language = pair.split("-", maxsplit=1)[0]
        expression = (
            f"({alternatives})"
            if source_language == "zh"
            else f"(?<!\\w)({alternatives})(?!\\w)"
        )
        pattern = re.compile(expression, re.IGNORECASE)
        pieces = pattern.split(text)
        # Chinese has no spaces between words, so add them for spaced languages.
        add_spaces = source_language == "zh" and not pair.endswith("-zh")

        translated: list[str] = []
        for index, piece in enumerate(pieces):
            if index % 2:
                translated.append(replacements.get(piece.casefold(), piece))
            else:
                leading = piece[: len(piece) - len(piece.lstrip())]
                trailing = piece[len(piece.rstrip()) :]
                content = piece.strip()
                if content and not any(character.isalnum() for character in content):
                    translated.append(piece.translate(_FULLWIDTH) if add_spaces else piece)
                    continue
                translated.append(
                    leading
                    + (self._translate_plain(content, pair) if content else "")
                    + trailing
                )
        if not add_spaces:
            return "".join(translated).strip()
        joined = " ".join(part.strip() for part in translated if part.strip())
        return re.sub(r" +([,.!?;:)])", r"\1", joined).replace("( ", "(")

    def _translate_plain(self, text: str, pair: str) -> str:
        if not text:
            return ""
        translator_data = self._get_translator(pair)
        quickmt = self._uses_quickmt(pair)
        if quickmt:
            source_tokenizer, target_tokenizer, translator = translator_data
            source_tokens = source_tokenizer.encode(text, out_type=str)
        else:
            tokenizer, translator = translator_data
            source_ids = tokenizer.encode(text, add_special_tokens=True)
            source_tokens = tokenizer.convert_ids_to_tokens(source_ids)
        result = translator.translate_batch(
            [source_tokens],
            beam_size=self._translation_width(pair),
            max_decoding_length=min(128, max(16, len(source_tokens) * 4 + 12)),
        )[0]
        if quickmt:
            translated = target_tokenizer.decode(result.hypotheses[0]).strip()
        else:
            output_ids = tokenizer.convert_tokens_to_ids(result.hypotheses[0])
            translated = tokenizer.decode(output_ids, skip_special_tokens=True).strip()
        return translated

    @timed_stage("speech_generation")
    def synthesize(self, text: str, language: str) -> AudioBuffer:
        normalized_text = " ".join(text.split())
        cache_key = (language, normalized_text)
        with self._locks["speech_cache"]:
            cached = self._speech_cache.get(cache_key)
            if cached is not None:
                self._speech_cache.move_to_end(cache_key)
                return cached

        voice = self._voice_for(language, normalized_text)
        tts = (self._get_fast_tts(language) if voice.startswith("fast-")
               else self._get_tts(language))
        import sherpa_onnx

        generation = sherpa_onnx.GenerationConfig()
        generation.sid = 0
        generation.speed = 1.0
        with self._locks["tts_generate"]:
            with self._locks["speech_cache"]:
                cached = self._speech_cache.get(cache_key)
                if cached is not None:
                    self._speech_cache.move_to_end(cache_key)
                    return cached
            synthesis_text = normalized_text
            if voice == "melo" and language in {"en", "zh"}:
                english = re.fullmatch(r"[A-Za-z]+(?: [A-Za-z]+)?[.!?]?", normalized_text)
                chinese = re.fullmatch(r"[\u4e00-\u9fff]{1,4}[。！？!?]?", normalized_text)
                words = re.findall(r"[A-Za-z]+", normalized_text) if english else []
                if chinese or (english and not any(
                    (word.isupper() and len(word) > 1)
                    or (len(word) == 1 and word not in {"I", "a", "A"})
                    for word in words
                )):
                    # A leading pause helps Melo retain the first syllable of
                    # short utterances. Keep the original text as the cache key.
                    synthesis_text = "……" + normalized_text
            generated = tts.generate(synthesis_text, generation)
            samples = np.asarray(generated.samples, dtype=np.float32)
            if samples.size == 0:
                raise RuntimeError("TTS returned no audio samples.")
            audio = AudioBuffer(samples, int(generated.sample_rate))
            with self._locks["speech_cache"]:
                self._speech_cache[cache_key] = audio
                self._speech_cache.move_to_end(cache_key)
                while len(self._speech_cache) > self.SPEECH_CACHE_SIZE:
                    self._speech_cache.popitem(last=False)
            return audio
