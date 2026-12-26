from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

ROOT_DIR = Path(__file__).resolve().parent.parent
# Models and .env live here. The installed app sets it, because its own folder is read-only.
DATA_DIR = Path(os.getenv("VOICE_BRIDGE_DATA_DIR") or ROOT_DIR)
load_dotenv(DATA_DIR / ".env")

STREAMING_STT_DIR = (
    "models/asr/sherpa-onnx-x-asr-480ms-streaming-zipformer-transducer-zh-en-punct-int8-2026-06-05"
)
SUPERSEDED_STREAMING_STT = "sherpa-onnx-streaming-zipformer-small-bilingual-zh-en-2023-02-16"
GIGAAM_DIR = "models/asr/sherpa-onnx-nemo-transducer-punct-giga-am-v4-ru-en-2026-11-28"


def _path_from_env(key: str, fallback: str) -> Path:
    value = Path(os.getenv(key, fallback)).expanduser()
    return value if value.is_absolute() else DATA_DIR / value


def _streaming_stt_dir() -> Path:
    path = _path_from_env("STREAMING_STT_MODEL_DIR", STREAMING_STT_DIR)
    # .env files written for earlier versions still name the model this one replaced.
    return DATA_DIR / STREAMING_STT_DIR if path.name == SUPERSEDED_STREAMING_STT else path


def _bool_from_env(key: str, fallback: bool = True) -> bool:
    value = os.getenv(key)
    if value is None:
        return fallback
    return value.strip().lower() not in {"false", "0", "no", "off"}


@dataclass(frozen=True)
class Settings:
    whisper_model: str
    model_device: str
    cpu_threads: int
    pipeline_workers: int
    whisper_beam_size: int
    translation_beam_size: int
    tts_provider: str
    vad_mode: int
    vad_silence_ms: int
    en_zh_dir: Path
    zh_en_dir: Path
    en_zh_id: str
    zh_en_id: str
    zh_en_engine: str
    quickmt_zh_en_dir: Path
    quickmt_zh_en_id: str
    quickmt_en_ru_dir: Path
    quickmt_en_ru_id: str
    quickmt_ru_en_dir: Path
    quickmt_ru_en_id: str
    tts_model_dir: Path
    russian_tts_model_dir: Path
    fast_tts_model_dir: Path
    streaming_stt_model_dir: Path
    russian_streaming_stt_model_dir: Path
    whisper_refinement: bool = True
    speech_output: bool = True
    gigaam_model_dir: Path = DATA_DIR / GIGAAM_DIR
    sensevoice_model_dir: Path = DATA_DIR / "models/asr/sensevoice-small-int8"


settings = Settings(
    whisper_model=os.getenv("WHISPER_MODEL", "small"),
    model_device=os.getenv("MODEL_DEVICE", "auto").strip().lower(),
    cpu_threads=min(256, max(1, int(os.getenv("CPU_THREADS", str(os.cpu_count() or 4))))),
    pipeline_workers=min(4, max(1, int(os.getenv("PIPELINE_WORKERS", "2")))),
    whisper_beam_size=min(5, max(1, int(os.getenv("WHISPER_BEAM_SIZE", "2")))),
    translation_beam_size=min(4, max(1, int(os.getenv("TRANSLATION_BEAM_SIZE", "2")))),
    tts_provider=os.getenv("TTS_PROVIDER", "auto").strip().lower(),
    vad_mode=min(3, max(0, int(os.getenv("VAD_MODE", "2")))),
    vad_silence_ms=min(1000, max(300, int(os.getenv("VAD_SILENCE_MS", "500")))),
    en_zh_dir=_path_from_env("MARIAN_EN_ZH_DIR", "models/marian/en-zh-ct2"),
    zh_en_dir=_path_from_env("MARIAN_ZH_EN_DIR", "models/marian/zh-en-ct2"),
    en_zh_id=os.getenv("MARIAN_EN_ZH_ID", "Helsinki-NLP/opus-mt-en-zh"),
    zh_en_id=os.getenv("MARIAN_ZH_EN_ID", "Helsinki-NLP/opus-mt-zh-en"),
    zh_en_engine=os.getenv("ZH_EN_TRANSLATION_ENGINE", "quickmt").strip().lower(),
    quickmt_zh_en_dir=_path_from_env("QUICKMT_ZH_EN_DIR", "models/quickmt/zh-en-ct2"),
    quickmt_zh_en_id=os.getenv("QUICKMT_ZH_EN_ID", "quickmt/quickmt-zh-en"),
    quickmt_en_ru_dir=_path_from_env("QUICKMT_EN_RU_DIR", "models/quickmt/en-ru-ct2"),
    quickmt_en_ru_id=os.getenv("QUICKMT_EN_RU_ID", "quickmt/quickmt-en-ru"),
    quickmt_ru_en_dir=_path_from_env("QUICKMT_RU_EN_DIR", "models/quickmt/ru-en-ct2"),
    quickmt_ru_en_id=os.getenv("QUICKMT_RU_EN_ID", "quickmt/quickmt-ru-en"),
    tts_model_dir=_path_from_env("TTS_MODEL_DIR", "models/tts/vits-melo-tts-zh_en"),
    russian_tts_model_dir=_path_from_env("RUSSIAN_TTS_MODEL_DIR", "models/tts/vits-piper-ru_RU-ruslan-medium"),
    fast_tts_model_dir=_path_from_env("FAST_TTS_MODEL_DIR", "models/tts/piper-en-zh"),
    streaming_stt_model_dir=_streaming_stt_dir(),
    russian_streaming_stt_model_dir=_path_from_env(
        "RUSSIAN_STREAMING_STT_MODEL_DIR",
        "models/asr/sherpa-onnx-streaming-t-one-russian-2025-09-08",
    ),
    whisper_refinement=_bool_from_env("WHISPER_REFINEMENT"),
    speech_output=_bool_from_env("SPEECH_OUTPUT"),
    gigaam_model_dir=_path_from_env("GIGAAM_MODEL_DIR", GIGAAM_DIR),
    sensevoice_model_dir=_path_from_env("SENSEVOICE_MODEL_DIR", "models/asr/sensevoice-small-int8"),
)

if settings.model_device not in {"auto", "cpu", "mps", "cuda"}:
    raise ValueError("MODEL_DEVICE must be auto, cpu, mps, or cuda.")
if settings.zh_en_engine not in {"quickmt", "opus-mt"}:
    raise ValueError("ZH_EN_TRANSLATION_ENGINE must be quickmt or opus-mt.")
if settings.tts_provider not in {"auto", "cpu", "mps", "cuda", "coreml"}:
    raise ValueError("TTS_PROVIDER must be auto, cpu, mps, coreml, or cuda.")
