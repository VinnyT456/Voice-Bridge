from __future__ import annotations

import asyncio
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from app.model_setup import DIRECTION_MODELS, ModelSetup
from app.model_storage import ENTRIES, ModelStorage


def fixture(root: Path) -> tuple[SimpleNamespace, ModelStorage]:
    values = {entry.config_key: root / "models" / entry.relative_path for entry in ENTRIES}
    values.update(zh_en_engine="quickmt", zh_en_dir=root / "models/marian/zh-en-ct2",
                  whisper_model="nonexistent-test-whisper")
    return SimpleNamespace(**values), ModelStorage(root, SimpleNamespace(**values))


def install(storage: ModelStorage, model_id: str) -> Path:
    entry = next(entry for entry in storage._entries() if entry.id == model_id)
    path = storage._path(entry)
    path.mkdir(parents=True)
    for name in entry.required:
        target = path / name
        if name == "espeak-ng-data":
            target.mkdir()
        else:
            target.write_bytes(b"model")
    return path


class StorageTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name).resolve()
        self.config, self.storage = fixture(self.root)

    def test_delete_persists_opt_out_and_reports_inventory(self) -> None:
        path = install(self.storage, "translation_en_zh")
        item = next(m for m in self.storage.inventory()["models"] if m["id"] == "translation_en_zh")
        self.assertTrue(item["installed"] and item["removable"])
        self.assertEqual(item["bytes"], 25)
        self.storage.delete("translation_en_zh")
        self.assertFalse(path.exists())
        restarted = ModelStorage(self.root, self.storage.config)
        self.assertEqual(restarted.removed_ids(), {"translation_en_zh"})
        restarted.allow_prepare({"tts"})
        self.assertEqual(restarted.removed_ids(), {"translation_en_zh"})
        restarted.allow_prepare({"translation_en_zh"})
        self.assertFalse(restarted.removed_ids())

    def test_custom_and_shared_locations_are_protected(self) -> None:
        path = install(self.storage, "tts")
        external = self.root / "outside"
        external.mkdir()
        self.storage.config.tts_model_dir = external
        with self.assertRaisesRegex(ValueError, "custom"):
            self.storage.delete("tts")
        self.assertTrue(path.exists())
        self.storage.config.tts_model_dir = path
        alias = self.root / "alias"
        alias.symlink_to(path, target_is_directory=True)
        self.storage.config.russian_tts_model_dir = alias
        with self.assertRaisesRegex(ValueError, "shared"):
            self.storage.delete("tts")
        self.assertTrue(path.exists())

    def test_symlink_in_tree_or_ancestor_is_never_deleted(self) -> None:
        path = install(self.storage, "tts")
        outside = self.root / "outside"
        outside.write_text("keep")
        (path / "link").symlink_to(outside)
        with self.assertRaisesRegex(ValueError, "symbolic link"):
            self.storage.delete("tts")
        self.assertEqual(outside.read_text(), "keep")
        (path / "link").unlink()
        path.rename(path.with_name("original"))
        path.symlink_to(path.with_name("original"), target_is_directory=True)
        with self.assertRaisesRegex(ValueError, "symbolic link"):
            self.storage.delete("tts")
        self.assertTrue(path.with_name("original").exists())

    def test_busy_and_unknown_models(self) -> None:
        install(self.storage, "tts")
        item = next(m for m in self.storage.inventory(busy=True)["models"] if m["id"] == "tts")
        self.assertFalse(item["removable"])
        with self.assertRaises(ValueError):
            self.storage.delete("../../outside")
        with self.assertRaises(ValueError):
            self.storage.delete("stt")

    def test_state_symlink_is_rejected(self) -> None:
        path = install(self.storage, "tts")
        outside = self.root / "outside"
        outside.write_text("[]")
        self.storage.state_path.symlink_to(outside)
        with self.assertRaisesRegex(ValueError, "symbolic link"):
            self.storage.delete("tts")
        self.assertTrue(path.exists())
        self.assertEqual(outside.read_text(), "[]")


class SetupTests(unittest.IsolatedAsyncioTestCase):
    async def test_automatic_setup_never_restores_removed_assets(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            _, storage = fixture(root)
            install(storage, "translation_en_zh")
            storage.delete("translation_en_zh")
            setup = ModelSetup(SimpleNamespace(status=lambda: {}), storage)
            result = await setup.start("both", automatic=True)
            self.assertEqual(result["state"], "not_started")
            self.assertIsNone(setup._task)
            self.assertEqual(storage.removed_ids(), {"translation_en_zh"})

    async def test_explicit_prepare_only_clears_selected_direction(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            _, storage = fixture(root)
            for model_id in ("translation_en_zh", "translation_zh_en"):
                install(storage, model_id)
                storage.delete(model_id)
            setup = ModelSetup(SimpleNamespace(), storage)
            async def no_download(direction: str) -> None:
                return None
            setup._run = no_download
            await setup.start("en")
            await setup._task
            self.assertEqual(storage.removed_ids(), {"translation_en_zh"})
            self.assertIn("translation_zh_en", DIRECTION_MODELS["en"])

    async def test_optional_failure_does_not_block_captions_or_other_voice(self) -> None:
        from unittest.mock import patch

        for failed in ("stt", "tts_fast"):
            with self.subTest(failed=failed), tempfile.TemporaryDirectory() as directory:
                _, storage = fixture(Path(directory).resolve())
                status = {
                    "stt": "download required",
                    "streaming_stt": "download required",
                    "translation_en_zh": "prepare model",
                    "translation_zh_en": "prepare model",
                    "tts_fast": "model files missing",
                }
                attempted = []
                warmed = []
                models = SimpleNamespace(status=lambda: status, warmup=warmed.append)
                setup = ModelSetup(models, storage)

                def prepare(model_id: str) -> None:
                    attempted.append(model_id)
                    if model_id == failed:
                        raise RuntimeError("test download failure")
                    status[model_id] = {
                        "stt": "downloaded; loads on first speech",
                        "streaming_stt": "downloaded; loads on startup",
                        "tts_fast": "loads on first speech",
                    }.get(model_id, "ready")

                setup._prepare = prepare
                with patch("app.model_setup.logger.exception"), \
                     patch("app.short_recognizer.short_recognizer.available", return_value=False):
                    await setup.start("both")
                    await setup._task
                self.assertEqual(attempted[:3], [
                    "streaming_stt", "translation_en_zh", "translation_zh_en",
                ])
                self.assertIn("stt", attempted)
                self.assertIn("tts_fast", attempted)
                self.assertTrue(setup._installed("streaming_stt", status))
                self.assertTrue(setup._installed("translation_en_zh", status))
                self.assertTrue(setup._installed("translation_zh_en", status))
                self.assertEqual(warmed, ["both"])
                self.assertEqual(setup.status()["state"], "error")
                self.assertIn(failed, setup.status()["error_detail"])

    async def test_melo_stands_in_for_a_removed_fast_voice(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            _, storage = fixture(Path(directory).resolve())
            status = {"tts": "loads on first speech", "tts_fast": "model files missing",
                      "streaming_stt": "ready", "translation_zh_en": "ready",
                      "stt": "downloaded; loads on first speech"}
            storage._save_removed({"tts_fast"})
            attempted = []
            models = SimpleNamespace(status=lambda: status, warmup=lambda direction: None)
            setup = ModelSetup(models, storage)
            setup._prepare = attempted.append
            self.assertIn("en", setup.prepared_directions(status))
            await setup.start("en", automatic=True)
            await setup._task
            self.assertEqual(attempted, [])
            self.assertEqual(setup.status()["state"], "ready")

    async def test_listening_loads_a_direction_that_is_not_warm(self) -> None:
        warmed = []
        models = SimpleNamespace(warmup=lambda direction, **options: warmed.append(direction))
        setup = ModelSetup(models, SimpleNamespace())
        setup._warmed.add("both")
        setup.warm_for_session("both")
        self.assertIsNone(setup._session_warmup)
        setup.warm_for_session("ru-en")
        setup.warm_for_session("ru-en")
        await setup._session_warmup
        self.assertEqual(warmed, ["ru-en"])

    async def test_downloads_only_the_picked_models_and_continue_past_failures(self) -> None:
        from unittest.mock import patch

        with tempfile.TemporaryDirectory() as directory:
            _, storage = fixture(Path(directory).resolve())
            install(storage, "tts_ru")
            storage.delete("tts_ru")
            warmed, attempted = [], []
            models = SimpleNamespace(status=lambda: {}, warmup=lambda *a, **k: warmed.append(a))
            setup = ModelSetup(models, storage)
            release = asyncio.Event()
            loop = asyncio.get_running_loop()

            def prepare(model_id: str) -> None:
                attempted.append(model_id)
                asyncio.run_coroutine_threadsafe(release.wait(), loop).result(5)
                if model_id == "translation_en_ru":
                    raise RuntimeError("offline")

            setup._prepare = prepare
            with self.assertRaisesRegex(ValueError, "Unknown"):
                await setup.start_downloads(["../outside"])
            with patch("app.model_setup.logger.exception"):
                first = await setup.start_downloads(["translation_en_ru", "tts_ru", "tts_ru"])
                self.assertEqual(first["total"], 2)
                # Another setup request must not be queued and then lost.
                with self.assertRaisesRegex(ValueError, "downloads to finish"):
                    await setup.start("both")
                with self.assertRaisesRegex(ValueError, "setup to finish"):
                    await setup.start_downloads(["tts"])
                release.set()
                await setup._task
            self.assertEqual(attempted, ["translation_en_ru", "tts_ru"])
            status = setup.status()
            self.assertEqual(status["state"], "error")
            self.assertEqual(status["downloads"], {"translation_en_ru": "failed", "tts_ru": "done"})
            self.assertIn("offline", status["error_detail"])
            self.assertFalse(warmed)
            self.assertFalse(storage.removed_ids())

    def test_archive_install_is_complete_or_absent(self) -> None:
        import io
        import tarfile
        from unittest.mock import patch

        from scripts import prepare_models

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            output = root / "models" / "voice"

            def fetch(names: tuple[str, ...]):
                def write(_url: str, path: Path) -> None:
                    with tarfile.open(path, "w:bz2") as bundle:
                        for name in names:
                            info = tarfile.TarInfo(name)
                            info.size = 4
                            bundle.addfile(info, io.BytesIO(b"data"))
                return write

            def run(*names: str, **options) -> None:
                with patch.object(prepare_models.urllib.request, "urlretrieve", fetch(names)):
                    prepare_models._install_archive("url", "voice", output, ("a", "b"), **options)

            with self.assertRaisesRegex(RuntimeError, "missing: b"):
                run("voice/a")
            self.assertFalse(output.exists())
            with self.assertRaises(tarfile.TarError):
                run("voice/a", "voice/b", "../../escape")
            self.assertFalse(output.exists())
            self.assertFalse((root / "escape").exists())
            run("./voice/a", "voice/b", "voice/extra", only_required=True)
            self.assertEqual({item.name for item in output.iterdir()}, {"a", "b"})
            self.assertEqual([item.name for item in output.parent.iterdir()], ["voice"])

    async def test_delete_rejects_busy_and_foreign_origin(self) -> None:
        from unittest.mock import Mock, patch

        from fastapi import HTTPException
        from starlette.requests import Request
        from app import api

        def request(origin: str | None = None) -> Request:
            headers = [(b"origin", origin.encode())] if origin else []
            return Request({"type": "http", "headers": headers})

        storage = Mock()
        with patch.object(api, "model_storage", storage), \
             patch.object(api, "runtime", SimpleNamespace(is_active=True)):
            with self.assertRaises(HTTPException) as busy:
                await api.delete_model(api.DeleteModelRequest(id="tts"), request())
            self.assertEqual(busy.exception.status_code, 409)
            with self.assertRaises(HTTPException) as forbidden:
                await api.delete_model(api.DeleteModelRequest(id="tts"), request("https://example.com"))
            self.assertEqual(forbidden.exception.status_code, 403)
        storage.check_delete.assert_not_called()
        storage.delete.assert_not_called()
