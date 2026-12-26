from __future__ import annotations

import asyncio
import logging
import sys
from contextlib import asynccontextmanager, suppress
from typing import Literal

import numpy as np
from fastapi import FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from dotenv import set_key
from pydantic import BaseModel, Field
from starlette.websockets import WebSocketDisconnected

from app.audio_runtime import AudioRuntime
from app.audio_devices import VirtualAudioDeviceError, list_virtual_microphones
from app.events import EventBroker
from app.config import ROOT_DIR, settings
from app.live_audio import LiveAudioSession, with_simplified_terms
from app.model_setup import ModelSetup
from app.model_storage import ModelStorage
from app.user_settings import load_user_settings, save_user_settings
from voice_translation.providers.local_cpu import LocalCPUModels

broker = EventBroker()
models = LocalCPUModels(settings)
runtime = AudioRuntime(
    models,
    vad_mode=settings.vad_mode,
    vad_silence_ms=settings.vad_silence_ms,
    whisper_refinement=settings.whisper_refinement,
    speech_output=settings.speech_output,
)
user_settings = load_user_settings()
models.set_glossary(with_simplified_terms(user_settings["glossary"]),
                    user_settings["glossary_enabled"])
model_storage = ModelStorage(ROOT_DIR, settings)
model_setup = ModelSetup(models, model_storage, whisper_refinement=settings.whisper_refinement,
                         speech_output=settings.speech_output)
model_operations = asyncio.Lock()
logger = logging.getLogger(__name__)
MODEL_SETUP_BUSY_STATES = {"downloading", "warming"}
live_sessions: set[LiveAudioSession] = set()


@asynccontextmanager
async def lifespan(_: FastAPI):
    # Start setup even when the UI is not open yet. This also kicks off first-run
    # downloads; `start` only warms models when every required file is present.
    await model_setup.start(automatic=True)
    yield


app = FastAPI(title="Voice Bridge", version="0.1.0", lifespan=lifespan)
UI_ORIGINS = [
    "tauri://localhost",
    "https://tauri.localhost",
    "http://tauri.localhost",
    "http://localhost:1420",
    "http://127.0.0.1:1420",
    "http://localhost:1430",
    "http://127.0.0.1:1430",
]
app.add_middleware(
    CORSMiddleware,
    allow_origins=UI_ORIGINS,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)


class PrepareModelsRequest(BaseModel):
    direction: Literal["both", "en", "zh", "en-ru", "ru-en"] = "both"


class DeleteModelRequest(BaseModel):
    id: str = Field(min_length=1, max_length=80)


class DownloadModelsRequest(BaseModel):
    ids: list[str] = Field(min_length=1, max_length=20)


class ProcessorRequest(BaseModel):
    model_device: Literal["auto", "cpu", "mps", "cuda"]


class AdvancedSettingsRequest(BaseModel):
    cpu_threads: int | None = Field(default=None, ge=1, le=256)
    whisper_beam_size: int | None = Field(default=None, ge=1, le=5)
    translation_beam_size: int | None = Field(default=None, ge=1, le=4)
    vad_silence_ms: int | None = Field(default=None, ge=300, le=1000)
    vad_mode: int | None = Field(default=None, ge=0, le=3)
    whisper_refinement: bool | None = None
    speech_output: bool | None = None


class GlossaryEntry(BaseModel):
    source_language: Literal["en", "zh", "ru"]
    target_language: Literal["en", "zh", "ru"]
    source_term: str = Field(min_length=1, max_length=80)
    target_term: str = Field(min_length=1, max_length=80)


class GlossarySettingsRequest(BaseModel):
    enabled: bool = True
    entries: list[GlossaryEntry] = Field(default_factory=list)


class PlaybackMetricRequest(BaseModel):
    elapsed_ms: float = Field(ge=0, le=120_000)


def _live_models_ready(direction: str, model_status: dict) -> bool:
    requirements = {
        "both": ("translation_en_zh", "translation_zh_en"),
        "zh": ("translation_en_zh",),
        "en": ("translation_zh_en",),
        "en-ru": ("translation_en_ru",),
        "ru-en": ("translation_ru_en",),
    }
    translations = requirements.get(direction)
    if not translations or any(model_status.get(key) != "ready" for key in translations):
        return False
    # Speech generation and Whisper refinement are optional for live captions.
    recognizer = "russian_streaming_stt" if direction == "ru-en" else "streaming_stt"
    return model_status.get(recognizer) in {"ready", "downloaded; loads on startup"}


def _ready_directions(model_status: dict) -> list[str]:
    return [direction for direction in ("both", "en", "zh", "en-ru", "ru-en")
            if _live_models_ready(direction, model_status)]


@app.get("/api/health")
async def health() -> dict[str, str]:
    return {"status": "ok"}


def _service_status() -> dict:
    status = runtime.status()
    return {**status, "model_setup": model_setup.status(),
            "ready_directions": _ready_directions(status["models"]),
            "prepared_directions": model_setup.prepared_directions(status["models"])}


@app.get("/api/status")
async def status() -> dict:
    return _service_status()


@app.get("/api/settings/glossary")
async def get_glossary_settings() -> dict:
    return {
        "enabled": user_settings["glossary_enabled"],
        "entries": user_settings["glossary"],
    }


@app.post("/api/settings/glossary")
async def configure_glossary(payload: GlossarySettingsRequest) -> dict:
    if len(payload.entries) > 100:
        raise HTTPException(status_code=422, detail="The glossary can contain at most 100 terms.")
    entries: list[dict[str, str]] = []
    seen: set[tuple[str, str, str]] = set()
    for entry in payload.entries:
        source_term = " ".join(entry.source_term.split())
        target_term = " ".join(entry.target_term.split())
        if not source_term or not target_term:
            raise HTTPException(status_code=422, detail="Glossary terms cannot be blank.")
        if entry.source_language == entry.target_language:
            raise HTTPException(
                status_code=422,
                detail="Choose different source and target languages for each term.",
            )
        key = (entry.source_language, entry.target_language, source_term.casefold())
        if key in seen:
            continue
        seen.add(key)
        entries.append(
            {
                "source_language": entry.source_language,
                "target_language": entry.target_language,
                "source_term": source_term,
                "target_term": target_term,
            }
        )
    user_settings["glossary"] = entries
    user_settings["glossary_enabled"] = payload.enabled
    models.set_glossary(with_simplified_terms(entries), payload.enabled)
    save_user_settings(user_settings)
    return {"enabled": payload.enabled, "entries": entries}


@app.post("/api/metrics/playback")
async def record_playback_metric(payload: PlaybackMetricRequest) -> dict[str, bool]:
    models.metrics.record_stage("playback", payload.elapsed_ms)
    return {"recorded": True}


@app.post("/api/speech/stop")
async def stop_speech(request: Request) -> dict[str, bool]:
    origin = request.headers.get("origin")
    if origin and origin not in UI_ORIGINS:
        raise HTTPException(status_code=403, detail="Origin is not allowed.")
    for session in live_sessions:
        # Sessions without stop_speaking() only lose the phrase that is playing now.
        stop_speaking = getattr(session, "stop_speaking", None)
        if stop_speaking:
            stop_speaking()
    sounddevice = sys.modules.get("sounddevice")  # Not imported means nothing has played.
    if sounddevice is not None:
        with suppress(Exception):  # Raises when nothing has played or it just finished.
            # abort(), not stop(): the thread blocked in play() closes the stream itself.
            sounddevice.get_stream().abort()
    return {"stopped": True}


@app.get("/api/audio/virtual-microphones")
async def virtual_microphones() -> dict:
    try:
        devices = list_virtual_microphones()
    except VirtualAudioDeviceError as exc:
        return {"devices": [], "message": str(exc)}
    return {"devices": devices}


@app.post("/api/settings/processor")
async def configure_processor(payload: ProcessorRequest) -> dict:
    if runtime.is_active:
        raise HTTPException(
            status_code=409,
            detail="Stop listening before changing the processor.",
        )
    if model_setup.status().get("state") in MODEL_SETUP_BUSY_STATES:
        raise HTTPException(
            status_code=409,
            detail="Wait for speech setup to finish before changing the processor.",
        )
    try:
        models.set_device(payload.model_device)
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc

    env_path = ROOT_DIR / ".env"
    set_key(str(env_path), "MODEL_DEVICE", payload.model_device, quote_mode="never")
    try:
        env_path.chmod(0o600)
    except OSError:
        pass
    model_setup.invalidate_warmup()
    await model_setup.warmup_if_ready()
    return _service_status()


@app.post("/api/settings/advanced")
async def configure_advanced_settings(payload: AdvancedSettingsRequest) -> dict:
    if runtime.is_active:
        raise HTTPException(
            status_code=409,
            detail="Stop listening before changing processing settings.",
        )
    if model_setup.status().get("state") in MODEL_SETUP_BUSY_STATES:
        raise HTTPException(
            status_code=409,
            detail="Wait for speech setup to finish before changing processing settings.",
        )
    previous_model_settings = models.status()
    values = payload.model_dump(exclude_none=True)
    cpu_threads = values.get("cpu_threads", previous_model_settings["cpu_threads"])
    whisper_beam_size = values.get("whisper_beam_size", previous_model_settings["whisper_beam_size"])
    translation_beam_size = values.get("translation_beam_size", previous_model_settings["translation_beam_size"])
    vad_mode = values.get("vad_mode", runtime.vad_mode)
    vad_silence_ms = values.get("vad_silence_ms", runtime.vad_silence_ms)
    previous_options = runtime.processing_options
    whisper_refinement = values.get("whisper_refinement", previous_options[0])
    speech_output = values.get("speech_output", previous_options[1])
    threads_changed = previous_model_settings["cpu_threads"] != cpu_threads
    options_changed = previous_options != (whisper_refinement, speech_output)
    try:
        models.set_runtime_settings(
            cpu_threads=cpu_threads,
            whisper_beam_size=whisper_beam_size,
            translation_beam_size=translation_beam_size,
        )
        runtime.set_vad(mode=vad_mode, silence_ms=vad_silence_ms)
        runtime.set_processing_options(whisper_refinement=whisper_refinement, speech_output=speech_output)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    env_path = ROOT_DIR / ".env"
    for key, value in values.items():
        set_key(str(env_path), key.upper(), str(value).lower(), quote_mode="never")
    try:
        env_path.chmod(0o600)
    except OSError:
        pass
    if options_changed:
        model_setup.set_processing_options(whisper_refinement=whisper_refinement, speech_output=speech_output)
    if threads_changed:
        model_setup.invalidate_warmup()
    if threads_changed or options_changed:
        await model_setup.warmup_if_ready()
    return _service_status()


@app.get("/api/models")
async def list_models() -> dict:
    busy = runtime.is_active or model_setup.status().get("state") in MODEL_SETUP_BUSY_STATES
    try:
        return model_storage.inventory(busy=busy)
    except (OSError, ValueError) as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@app.post("/api/models/delete")
async def delete_model(payload: DeleteModelRequest, request: Request) -> dict:
    origin = request.headers.get("origin")
    if origin and origin not in UI_ORIGINS:
        raise HTTPException(status_code=403, detail="Origin is not allowed.")
    async with model_operations:
        if runtime.is_active or model_setup.status().get("state") in MODEL_SETUP_BUSY_STATES:
            raise HTTPException(status_code=409, detail="Stop listening and wait for speech setup to finish.")
        try:
            model_storage.check_delete(payload.id)
            # Release loaded native model instances before deleting their files.
            models.discard_loaded_models()
            if payload.id == "sensevoice":
                from app.short_recognizer import short_recognizer
                short_recognizer.reset()
            try:
                model_storage.delete(payload.id)
            finally:
                model_setup.mark_removed()
            return model_storage.inventory()
        except (OSError, ValueError) as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc


@app.post("/api/models/download")
async def download_models(payload: DownloadModelsRequest, request: Request) -> dict:
    origin = request.headers.get("origin")
    if origin and origin not in UI_ORIGINS:
        raise HTTPException(status_code=403, detail="Origin is not allowed.")
    async with model_operations:
        if runtime.is_active or model_setup.status().get("state") in MODEL_SETUP_BUSY_STATES:
            raise HTTPException(status_code=409, detail="Stop listening and wait for speech setup to finish.")
        try:
            return {"model_setup": await model_setup.start_downloads(payload.ids)}
        except (OSError, ValueError) as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc


@app.post("/api/models/prepare")
async def prepare_models(payload: PrepareModelsRequest | None = None) -> dict:
    async with model_operations:
        if runtime.is_active:
            raise HTTPException(status_code=409, detail="Stop listening before preparing speech.")
        try:
            return {"model_setup": await model_setup.start(payload.direction if payload else "both")}
        except (OSError, ValueError) as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc


@app.websocket("/ws")
async def events(websocket: WebSocket) -> None:
    origin = websocket.headers.get("origin", "")
    if origin and origin not in UI_ORIGINS:
        await websocket.close(code=1008)
        return
    await websocket.accept()
    queue = broker.subscribe()
    try:
        await websocket.send_json({"type": "status", "message": "Connected to local service"})
        while True:
            await websocket.send_json(await queue.get())
    except WebSocketDisconnect:
        pass
    finally:
        broker.unsubscribe(queue)


@app.websocket("/ws/live-audio")
async def live_audio(websocket: WebSocket) -> None:
    origin = websocket.headers.get("origin", "")
    if origin and origin not in UI_ORIGINS:
        logger.warning("Rejected live audio WebSocket origin: %s", origin)
        await websocket.close(code=1008)
        return

    source = websocket.query_params.get("source", "microphone")
    direction = websocket.query_params.get("direction", "both")
    requested_output = websocket.query_params.get("mic_output_device")
    mic_output_device = None
    if source not in {"microphone", "system"} or direction not in {"both", "en", "zh", "en-ru", "ru-en"}:
        await websocket.close(code=1008)
        return
    if requested_output is not None:
        if not runtime.processing_options[1]:
            await websocket.close(code=1008, reason="Enable speech output before using a virtual microphone.")
            return
        try:
            mic_output_device = int(requested_output)
            available_devices = {
                int(device["id"]) for device in list_virtual_microphones()
            }
            if source != "microphone" or mic_output_device not in available_devices:
                raise ValueError("Choose an available virtual microphone.")
        except (TypeError, ValueError, VirtualAudioDeviceError) as exc:
            await websocket.close(code=1008, reason=str(exc))
            return

    async with model_operations:
        setup_state = model_setup.status().get("state")
        if setup_state in MODEL_SETUP_BUSY_STATES:
            await websocket.close(code=1013, reason="Wait for speech setup to finish.")
            return
        model_status = models.status()
        if not _live_models_ready(direction, model_status):
            await websocket.close(code=1013, reason="Prepare speech before starting live translation.")
            return
        output_voice = "tts_ru" if direction == "en-ru" else "tts"
        if mic_output_device is not None and model_status.get(output_voice) in {None, "model files missing"}:
            await websocket.close(code=1013, reason="Prepare the translated voice before using a virtual microphone.")
            return

        await websocket.accept()
        session = LiveAudioSession(
            models,
            broker,
            source=source,
            direction=direction,
            vad_mode=runtime.vad_mode,
            silence_ms=runtime.vad_silence_ms,
            mic_output_device=mic_output_device,
            whisper_refinement=runtime.processing_options[0],
            speech_output=runtime.processing_options[1],
        )
        runtime.start_session(session.session_id, source)
        live_sessions.add(session)
        model_setup.warm_for_session(direction)
    status_event = {"type": "live_status", "source": source, "session_id": session.session_id}
    try:
        await websocket.send_json({"type": "live_status", "state": "listening"})
        await broker.publish({**status_event, "state": "listening"})
        audio_stream_reported = False
        audio_detected = False
        while True:
            message = await websocket.receive()
            if message["type"] == "websocket.disconnect":
                break
            packet = message.get("bytes")
            if packet is not None:
                if source == "system" and not audio_stream_reported:
                    audio_stream_reported = True
                    await broker.publish({**status_event, "state": "audio_stream"})
                if source == "system" and not audio_detected:
                    usable = packet[: len(packet) - (len(packet) % 2)]
                    if usable:
                        samples = np.frombuffer(usable, dtype="<i2")
                        if samples.size and (int(samples.max()) >= 128 or int(samples.min()) <= -128):
                            audio_detected = True
                            await broker.publish({**status_event, "state": "audio_detected"})
                await session.push(packet)
                continue
            if message.get("text") == "flush":
                await session.flush()
                await websocket.send_json({"type": "live_status", "state": "flushed"})
    except (WebSocketDisconnect, WebSocketDisconnected):
        pass
    except Exception:
        logger.exception("Live audio session failed")
    finally:
        await session.close()
        live_sessions.discard(session)
        runtime.stop_session(session.session_id)
        await broker.publish({**status_event, "state": "stopped"})


