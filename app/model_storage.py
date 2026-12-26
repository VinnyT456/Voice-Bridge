"""Inventory and removal of model directories owned by this installation."""

from __future__ import annotations

import json
import os
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class ModelEntry:
    id: str
    name: str
    stage: str
    relative_path: str
    config_key: str
    required: tuple[str, ...]


MARIAN_FILES = ("model.bin", "config.json", "source.spm", "target.spm", "vocab.json")
QUICKMT_FILES = (
    "model.bin", "config.json", "src.spm.model", "tgt.spm.model",
    "source_vocabulary.json", "target_vocabulary.json",
)
STREAM_FILES = ("tokens.txt", "encoder.int8.onnx", "decoder.onnx", "joiner.int8.onnx")
GIGAAM_FILES = ("tokens.txt", "encoder.int8.onnx", "decoder.onnx", "joiner.onnx")
ENTRIES = (
    ModelEntry("streaming_stt", "English / Chinese live speech", "stt",
               "asr/sherpa-onnx-x-asr-480ms-streaming-zipformer-transducer-zh-en-punct-int8-2026-06-05",
               "streaming_stt_model_dir", STREAM_FILES),
    ModelEntry("russian_streaming_stt", "Russian live speech", "stt",
               "asr/sherpa-onnx-streaming-t-one-russian-2025-09-08",
               "russian_streaming_stt_model_dir", ("model.onnx", "tokens.txt")),
    ModelEntry("translation_en_zh", "English to Chinese", "translation",
               "marian/en-zh-ct2", "en_zh_dir", MARIAN_FILES),
    ModelEntry("translation_zh_en", "Chinese to English", "translation",
               "quickmt/zh-en-ct2", "quickmt_zh_en_dir", QUICKMT_FILES),
    ModelEntry("translation_en_ru", "English to Russian", "translation",
               "quickmt/en-ru-ct2", "quickmt_en_ru_dir", QUICKMT_FILES),
    ModelEntry("translation_ru_en", "Russian to English", "translation",
               "quickmt/ru-en-ct2", "quickmt_ru_en_dir", QUICKMT_FILES),
    ModelEntry("tts", "English / Chinese voice", "tts",
               "tts/vits-melo-tts-zh_en", "tts_model_dir",
               ("model.onnx", "lexicon.txt", "tokens.txt")),
    ModelEntry("tts_fast", "Fast English and Chinese voices", "tts",
               "tts/piper-en-zh", "fast_tts_model_dir",
               ("en/en_US-ljspeech-medium.onnx", "en/tokens.txt", "en/espeak-ng-data",
                "zh/zh_CN-chaowen-medium.onnx", "zh/tokens.txt", "zh/lexicon.txt")),
    ModelEntry("tts_ru", "Russian voice", "tts",
               "tts/vits-piper-ru_RU-ruslan-medium", "russian_tts_model_dir",
               ("ru_RU-ruslan-medium.onnx", "tokens.txt", "espeak-ng-data")),
    ModelEntry("sensevoice", "Chinese captions and short previews", "stt",
               "asr/sensevoice-small-int8", "sensevoice_model_dir",
               ("model.int8.onnx", "tokens.txt")),
    ModelEntry("gigaam", "English and Russian captions", "stt",
               "asr/sherpa-onnx-nemo-transducer-punct-giga-am-v4-ru-en-2026-11-28", "gigaam_model_dir", GIGAAM_FILES),
)

# Approximate transfer sizes, shown before a download.
DOWNLOAD_BYTES = {
    "streaming_stt": 134_000_000, "russian_streaming_stt": 129_000_000,
    "translation_en_zh": 315_000_000, "translation_zh_en": 410_000_000,
    "translation_en_ru": 404_000_000, "translation_ru_en": 415_000_000,
    "tts": 167_000_000, "tts_fast": 128_000_000, "tts_ru": 67_000_000, "sensevoice": 163_000_000,
    "gigaam": 167_000_000,
}
WHISPER_DOWNLOAD_BYTES = {"small": 486_000_000, "medium": 1_530_000_000}
MODEL_IDS = frozenset(DOWNLOAD_BYTES) | {"stt"}


def _absolute(path: Path) -> Path:
    # Normalize .. without following links.
    return Path(os.path.abspath(path))


def _has_link(path: Path) -> bool:
    return any(part.is_symlink() for part in (path, *path.parents))


def _tree_info(path: Path) -> tuple[int, bool, bool]:
    """Return regular-file bytes, whether files exist, and whether links exist."""
    if _has_link(path):
        return 0, False, True
    if not path.is_dir():
        return 0, path.is_file(), False
    size = 0
    files = False
    links = False
    for directory, dirs, names in os.walk(path, followlinks=False):
        base = Path(directory)
        for name in list(dirs):
            if (base / name).is_symlink():
                links = True
                dirs.remove(name)
        for name in names:
            item = base / name
            if item.is_symlink():
                links = True
            elif item.is_file():
                info = item.stat()
                if info.st_nlink > 1:
                    links = True
                files = True
                size += info.st_size
    return size, files, links


class ModelStorage:
    def __init__(self, root: Path, config: Any) -> None:
        self.root = _absolute(root) / "models"
        self.config = config
        self.state_path = self.root / ".voice-bridge-removed.json"

    def _entries(self) -> list[ModelEntry]:
        entries = list(ENTRIES)
        if self.config.zh_en_engine != "quickmt":
            entries[3] = ModelEntry("translation_zh_en", "Chinese to English",
                                   "translation", "marian/zh-en-ct2", "zh_en_dir",
                                   MARIAN_FILES)
        return entries

    def _path(self, entry: ModelEntry) -> Path:
        return _absolute(Path(getattr(self.config, entry.config_key)))

    def _managed_reason(self, entry: ModelEntry, entries: list[ModelEntry]) -> str | None:
        path = self._path(entry)
        expected = self.root / entry.relative_path
        if path != expected:
            return "This model uses a custom location."
        if _has_link(path):
            return "This model location contains a symbolic link."
        # Another configured model may share or contain this directory.
        others = [self._path(other) for other in entries if other.id != entry.id]
        whisper = Path(str(self.config.whisper_model)).expanduser()
        if whisper.is_dir():
            others.append(_absolute(whisper))
        # Include inactive translation configurations and resolve aliases only for
        # comparison. A custom symlink must never make a shared directory removable.
        for key in ("zh_en_dir", "quickmt_zh_en_dir"):
            if key != entry.config_key:
                others.append(_absolute(Path(getattr(self.config, key))))
        others = [other.resolve() for other in others]
        if any(path == other or path in other.parents or other in path.parents
               for other in others):
            return "This location is shared with another model."
        _, _, links = _tree_info(path)
        if links:
            return "This model contains symbolic links or shared hard links."
        return None

    def inventory(self, busy: bool = False) -> dict[str, list[dict[str, Any]]]:
        entries = self._entries()
        result = []
        for entry in entries:
            path = self._path(entry)
            reason = self._managed_reason(entry, entries)
            if path == self.root / entry.relative_path and not _has_link(path):
                size, files, links = _tree_info(path)
            else:
                # Inspect only known files in custom locations.
                files = any((path / name).is_file() for name in entry.required)
                size = sum((path / name).stat().st_size for name in entry.required
                           if (path / name).is_file())
                links = False
            installed = files and all((path / name).exists() for name in entry.required)
            if reason is None and links:
                reason = "This model contains symbolic links or shared hard links."
            if reason is None and busy:
                reason = "Stop listening and wait for speech setup to finish."
            if reason is None and not files:
                reason = "This model is not installed."
            item = dict(id=entry.id, name=entry.name, stage=entry.stage, bytes=size,
                        installed=installed, removable=reason is None,
                        download_bytes=DOWNLOAD_BYTES[entry.id])
            if reason:
                item["reason"] = reason
            result.append(item)
        # Whisper uses a shared Hugging Face cache, which may serve other apps.
        whisper_path = self._whisper_path()
        whisper_bytes = 0
        if whisper_path is not None:
            for name in ("model.bin", "config.json", "tokenizer.json", "vocabulary.json",
                         "vocabulary.txt", "preprocessor_config.json"):
                file = whisper_path / name
                if file.is_file():
                    whisper_bytes += file.stat().st_size
        result.append(dict(id="stt", name=f"Whisper ({self.config.whisper_model})",
                           stage="stt", bytes=whisper_bytes,
                           installed=whisper_path is not None and (whisper_path / "model.bin").is_file(),
                           download_bytes=WHISPER_DOWNLOAD_BYTES.get(str(self.config.whisper_model)),
                           removable=False, reason="Whisper uses a shared or custom model location."))
        return {"models": result}

    def bytes_on_disk(self, model_id: str) -> int:
        """Size of the finished and partial files under the model's own directory."""
        entry = next((item for item in self._entries() if item.id == model_id), None)
        if entry is None:
            return 0
        path = self._path(entry)
        try:
            return _tree_info(path)[0] + _tree_info(path.parent / f".download-{path.name}")[0]
        except OSError:  # Files move while a download runs.
            return 0

    def _whisper_path(self) -> Path | None:
        path = Path(str(self.config.whisper_model)).expanduser()
        if path.is_dir():
            return path
        try:
            from faster_whisper.utils import download_model
            return Path(download_model(str(self.config.whisper_model), local_files_only=True))
        except Exception:
            return None

    def removed_ids(self) -> set[str]:
        if _has_link(self.state_path):
            raise ValueError("The model storage state is a symbolic link.")
        try:
            data = json.loads(self.state_path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return set()
        except (OSError, json.JSONDecodeError) as exc:
            raise ValueError("Could not read the model storage state.") from exc
        if not isinstance(data, list) or not all(isinstance(x, str) for x in data):
            raise ValueError("Invalid model storage state.")
        return set(data)

    def _save_removed(self, ids: set[str]) -> None:
        if _has_link(self.state_path):
            raise ValueError("The model storage state is a symbolic link.")
        self.root.mkdir(parents=True, exist_ok=True)
        temporary = None
        try:
            with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=self.root,
                                             delete=False) as output:
                temporary = Path(output.name)
                json.dump(sorted(ids), output)
            os.replace(temporary, self.state_path)
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)

    def allow_prepare(self, ids: set[str]) -> None:
        removed = self.removed_ids()
        if removed & ids:
            self._save_removed(removed - ids)

    def check_delete(self, model_id: str) -> Path:
        entries = self._entries()
        entry = next((item for item in entries if item.id == model_id), None)
        if entry is None:
            raise ValueError("This model cannot be removed.")
        reason = self._managed_reason(entry, entries)
        if reason:
            raise ValueError(reason)
        path = self._path(entry)
        _, files, _ = _tree_info(path)
        if not path.is_dir() or not files:
            raise ValueError("This model is not installed.")
        return path

    def check_sensevoice_install(self) -> Path:
        entries = self._entries()
        entry = next(item for item in entries if item.id == "sensevoice")
        reason = self._managed_reason(entry, entries)
        if reason:
            raise ValueError(reason)
        path = self._path(entry)
        if path.exists() and not all((path / name).is_file() for name in entry.required):
            raise ValueError("The short-phrase model location is incomplete. Remove it before installing.")
        return path

    def delete(self, model_id: str) -> None:
        path = self.check_delete(model_id)
        # Persist the opt-out before removing any files, including on partial failure.
        self._save_removed(self.removed_ids() | {model_id})
        shutil.rmtree(path)
