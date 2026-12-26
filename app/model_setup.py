from __future__ import annotations

import asyncio
import logging
from pathlib import Path
from typing import Any

from app.config import DATA_DIR, settings
from app.model_storage import DOWNLOAD_BYTES, MODEL_IDS

logger = logging.getLogger(__name__)

# Preparation includes optional speech output and Whisper refinement for the
# selected direction. Live captions can still run without those two features.
DIRECTION_MODELS = {
    "both": ("stt", "gigaam", "streaming_stt", "translation_en_zh", "translation_zh_en", "tts_fast"),
    "en": ("stt", "streaming_stt", "translation_zh_en", "tts_fast"),
    "zh": ("stt", "gigaam", "streaming_stt", "translation_en_zh", "tts_fast"),
    "en-ru": ("stt", "gigaam", "streaming_stt", "translation_en_ru", "tts_ru"),
    "ru-en": ("stt", "gigaam", "russian_streaming_stt", "translation_ru_en", "tts_fast"),
}


PREPARE_MESSAGES = {
    "stt": "Preparing speech refinement…",
    "gigaam": "Preparing English and Russian captions…",
    "streaming_stt": "Preparing English and Chinese live speech recognition…",
    "russian_streaming_stt": "Preparing Russian live speech recognition…",
    "translation_en_zh": "Preparing English-to-Chinese translation…",
    "translation_zh_en": "Preparing Chinese-to-English translation…",
    "translation_en_ru": "Preparing English-to-Russian translation…",
    "translation_ru_en": "Preparing Russian-to-English translation…",
    "tts": "Preparing the English and Chinese voice…",
    "tts_ru": "Preparing the Russian voice…",
    "tts_fast": "Preparing the fast English and Chinese voices…",
    "sensevoice": "Preparing short-phrase recognition…",
}


class ModelSetup:
    """Background preparation with persistent opt-outs for removed models."""

    def __init__(self, models: Any, storage: Any, *, whisper_refinement: bool = True,
                 speech_output: bool = True) -> None:
        self.models = models
        self.storage = storage
        self.whisper_refinement = whisper_refinement
        self.speech_output = speech_output
        self._task: asyncio.Task[None] | None = None
        self._session_warmup: asyncio.Task[None] | None = None
        self._lock = asyncio.Lock()
        self._warmed: set[str] = set()
        self._queued: set[str] = set()
        self._status: dict[str, Any] = {
            "state": "not_started",
            "stage": "idle",
            "message": "Speech models are prepared on first launch.",
            "completed": 0,
            "total": len(DIRECTION_MODELS["both"]) + 1,
        }

    def status(self) -> dict[str, Any]:
        status = dict(self._status)
        stage = status["stage"]
        if status["state"] == "downloading" and stage in DOWNLOAD_BYTES and stage != "sensevoice":
            status["stage_bytes"] = self.storage.bytes_on_disk(stage)
            status["stage_total_bytes"] = DOWNLOAD_BYTES[stage]
        return status

    @property
    def downloading_selection(self) -> bool:
        return self._task is not None and not self._task.done() and "downloads" in self._status

    def _clear_result(self) -> None:
        self._status.pop("error_detail", None)
        self._status.pop("downloads", None)

    def invalidate_warmup(self) -> None:
        self._warmed.clear()
        self._clear_result()
        self._status.update(state="not_started", stage="idle",
                            message="Prepare speech to load the selected models.",
                            completed=0, total=len(DIRECTION_MODELS["both"]) + 1)

    def mark_removed(self) -> None:
        self.invalidate_warmup()
        self._status["message"] = "A model was removed. Prepare speech to restore it."

    def set_processing_options(self, *, whisper_refinement: bool, speech_output: bool) -> None:
        if (self.whisper_refinement, self.speech_output) != (whisper_refinement, speech_output):
            self.whisper_refinement = whisper_refinement
            self.speech_output = speech_output
            self.invalidate_warmup()

    def _required(self, direction: str) -> tuple[str, ...]:
        return tuple(model_id for model_id in DIRECTION_MODELS[direction]
                     if (model_id not in {"stt", "gigaam"} or self.whisper_refinement)
                     and (model_id not in {"tts_fast", "tts_ru"} or self.speech_output))

    def _installed(self, model_id: str, status: dict) -> bool:
        if model_id == "stt":
            return status.get("stt") in {"ready after first use", "downloaded; loads on first speech"}
        if model_id in {"streaming_stt", "gigaam", "russian_streaming_stt"}:
            return status.get(model_id) in {"ready", "downloaded; loads on startup"}
        if model_id.startswith("translation_"):
            return status.get(model_id) == "ready"
        return status.get(model_id) not in {None, "model files missing"}

    def _has_fallback(self, model_id: str, status: dict) -> bool:
        """The Melo voice can stand in for the fast English and Chinese voices."""
        return model_id == "tts_fast" and self._installed("tts", status)

    def prepared_directions(self, status: dict) -> list[str]:
        return [direction for direction in DIRECTION_MODELS
                if all(self._installed(model_id, status) or self._has_fallback(model_id, status)
                       for model_id in self._required(direction))]

    async def start(self, direction: str = "both", *, automatic: bool = False) -> dict[str, Any]:
        if direction not in DIRECTION_MODELS:
            direction = "both"
        async with self._lock:
            if self.downloading_selection:
                raise ValueError("Wait for the current downloads to finish.")
            required = set(self._required(direction))
            if automatic:
                try:
                    removed = self.storage.removed_ids()
                except (OSError, ValueError) as exc:
                    self._status.update(state="error", message="Could not read model storage settings.",
                                        error_detail=str(exc))
                    return self.status()
                status = self.models.status() if removed & required else {}
                if any(not self._has_fallback(model_id, status) for model_id in removed & required):
                    self.mark_removed()
                    return self.status()
            if not automatic:
                self.storage.allow_prepare(required)
            if self._task is not None and not self._task.done():
                if direction not in self._warmed:
                    self._queued.add(direction)
                return self.status()
            if direction in self._warmed:
                self._finish()
                return self.status()
            self._clear_result()
            self._status.update(state="downloading", stage="prepare",
                                message="Preparing speech models…", completed=0,
                                total=len(self._required(direction)) + 1)
            self._task = asyncio.create_task(self._run(direction), name="prepare-local-models")
            return self.status()

    async def start_downloads(self, model_ids: list[str]) -> dict[str, Any]:
        """Download exactly the models the user picked, one after another."""
        ids = list(dict.fromkeys(model_ids))
        if not ids or not MODEL_IDS.issuperset(ids):
            raise ValueError("Unknown model.")
        async with self._lock:
            if self._task is not None and not self._task.done():
                raise ValueError("Wait for speech setup to finish.")
            self.storage.allow_prepare(set(ids))
            self._clear_result()
            self._status.update(state="downloading", stage="download", message="Preparing speech models…",
                                completed=0, total=len(ids), downloads=dict.fromkeys(ids, "waiting"))
            self._task = asyncio.create_task(self._run_downloads(ids), name="download-models")
            return self.status()

    async def _run_downloads(self, ids: list[str]) -> None:
        errors: list[str] = []

        def mark(model_id: str, state: str) -> None:
            self._status["downloads"] = {**self._status["downloads"], model_id: state}

        for model_id in ids:
            mark(model_id, "downloading")
            self._status.update(stage=model_id, message=PREPARE_MESSAGES[model_id])
            try:
                await asyncio.to_thread(self._prepare, model_id)
                mark(model_id, "done")
            except (Exception, SystemExit) as exc:
                # One failed download must not stop the rest.
                logger.exception("Model download failed: %s", model_id)
                errors.append(f"{model_id}: {exc}")
                mark(model_id, "failed")
            self._status["completed"] += 1
        try:
            await self._warm_new_models(ids)
        except Exception:
            # The files are installed and load again on first use.
            logger.exception("Warmup after download failed")
        if errors:
            self._status.update(state="error", stage="download",
                                message="Some downloads failed. Check your connection and try again.",
                                error_detail="\n".join(errors))
        else:
            self._status.update(state="ready", stage="complete", message="Downloads finished.")

    async def _warm_new_models(self, ids: list[str]) -> None:
        """Load only the default direction. Other models load on first use."""
        self._status.update(state="warming", stage="warmup",
                            message="Loading speech models for faster replies…")
        if "both" not in self._warmed and "both" in self.prepared_directions(self.models.status()):
            await asyncio.to_thread(self.models.warmup, "both", whisper_refinement=self.whisper_refinement,
                                    speech_output=self.speech_output)
            self._warmed.add("both")
        if "sensevoice" in ids:
            from app.short_recognizer import short_recognizer
            if short_recognizer.available():
                await asyncio.to_thread(short_recognizer.warmup)

    async def _run(self, direction: str) -> None:
        optional_errors: list[str] = []
        try:
            while True:
                status = self.models.status()
                # Install caption models first so optional downloads cannot block them.
                required = self._required(direction)
                optional = {"stt", "gigaam", "tts_fast", "tts_ru"}
                ordered = [model_id for model_id in required if model_id not in optional]
                ordered += [model_id for model_id in required if model_id in optional]
                direction_failed = False
                for model_id in ordered:
                    # A removed fast voice stays removed while Melo can speak for it.
                    skipped = (self._has_fallback(model_id, status)
                               and model_id in self.storage.removed_ids())
                    if not skipped and not self._installed(model_id, status):
                        self._status.update(state="downloading", stage=model_id,
                                            message=PREPARE_MESSAGES[model_id])
                        try:
                            await asyncio.to_thread(self._prepare, model_id)
                        except (Exception, SystemExit) as exc:
                            if model_id not in optional:
                                raise
                            logger.exception("Optional model preparation failed: %s", model_id)
                            optional_errors.append(f"{model_id}: {exc}")
                            direction_failed = True
                    self._status["completed"] += 1
                self._status.update(state="warming", stage="warmup",
                                    message="Loading speech models for faster replies…")
                options = {} if self.whisper_refinement and self.speech_output else {
                    "whisper_refinement": self.whisper_refinement, "speech_output": self.speech_output
                }
                await asyncio.to_thread(self.models.warmup, direction, **options)
                # An installed optional preview must never prevent ordinary captions.
                if self.whisper_refinement and direction in {"both", "en", "zh"}:
                    try:
                        from app.short_recognizer import short_recognizer
                        if short_recognizer.available():
                            await asyncio.to_thread(short_recognizer.warmup)
                    except Exception:
                        logger.exception("Optional short-phrase warmup failed")
                self._status["completed"] += 1
                if not direction_failed:
                    self._warmed.add(direction)
                if not self._queued:
                    break
                direction = sorted(self._queued)[0]
                self._queued.discard(direction)
                self._status.update(completed=0, total=len(self._required(direction)) + 1)
            if optional_errors:
                self._status.update(state="error", stage="optional",
                                    message="Captions are available. Retry to prepare the missing speech features.",
                                    error_detail="\n".join(optional_errors))
            else:
                self._finish()
        except (Exception, SystemExit) as exc:
            logger.exception("Local speech setup failed")
            self._queued.clear()
            self._status.update(state="error", message="Setup stopped. Press Try again to restart it.",
                                error_detail=str(exc))

    def _prepare(self, model_id: str) -> None:
        from scripts.prepare_models import (
            prepare_fast_tts,
            prepare_gigaam,
            prepare_quickmt_translation,
            prepare_russian_streaming_stt,
            prepare_russian_tts,
            prepare_streaming_stt,
            prepare_tts,
            prepare_translation_pair,
        )

        if model_id == "stt":
            self.models.download_stt()
        elif model_id == "gigaam":
            prepare_gigaam(Path(settings.gigaam_model_dir))
        elif model_id == "streaming_stt":
            prepare_streaming_stt(Path(settings.streaming_stt_model_dir))
        elif model_id == "russian_streaming_stt":
            prepare_russian_streaming_stt(Path(settings.russian_streaming_stt_model_dir))
        elif model_id == "translation_en_zh":
            prepare_translation_pair(settings.en_zh_id, Path(settings.en_zh_dir))
        elif model_id == "translation_zh_en":
            if settings.zh_en_engine == "quickmt":
                prepare_quickmt_translation(settings.quickmt_zh_en_id, Path(settings.quickmt_zh_en_dir))
            else:
                prepare_translation_pair(settings.zh_en_id, Path(settings.zh_en_dir))
        elif model_id == "translation_en_ru":
            prepare_quickmt_translation(settings.quickmt_en_ru_id, Path(settings.quickmt_en_ru_dir))
        elif model_id == "translation_ru_en":
            prepare_quickmt_translation(settings.quickmt_ru_en_id, Path(settings.quickmt_ru_en_dir))
        elif model_id == "tts":
            expected = DATA_DIR / "models/tts/vits-melo-tts-zh_en"
            if Path(settings.tts_model_dir) != expected:
                raise RuntimeError("Install the shared voice at the configured TTS_MODEL_DIR.")
            prepare_tts()
        elif model_id == "tts_fast":
            prepare_fast_tts(Path(settings.fast_tts_model_dir))
        elif model_id == "tts_ru":
            prepare_russian_tts(Path(settings.russian_tts_model_dir))
        elif model_id == "sensevoice":
            from scripts.prepare_sensevoice import prepare_sensevoice
            prepare_sensevoice(self.storage.check_sensevoice_install())
        else:
            raise ValueError(f"Unknown model: {model_id}")

    def _finish(self) -> None:
        self._status.update(state="ready", stage="complete", message="Speech features are ready.",
                            completed=int(self._status["total"]))

    def warm_for_session(self, direction: str) -> None:
        """Load a direction in the background as listening starts, so its first phrase is quick."""
        if direction in self._warmed or self._session_warmup is not None:
            return

        async def warm() -> None:
            try:
                await asyncio.to_thread(self.models.warmup, direction,
                                        whisper_refinement=self.whisper_refinement,
                                        speech_output=self.speech_output)
            except Exception:
                # Listening still works: each model also loads when it is first needed.
                logger.exception("Could not load models ahead of the first phrase")
            finally:
                self._session_warmup = None

        self._session_warmup = asyncio.create_task(warm(), name="warm-session-models")

    async def warmup_if_ready(self) -> dict[str, Any]:
        status = self.models.status()
        if not all(self._installed(model_id, status) for model_id in self._required("both")):
            return self.status()
        return await self.start("both", automatic=True)
