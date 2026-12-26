from __future__ import annotations

import asyncio
import hashlib
import io
import tarfile
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from app.model_setup import ModelSetup
from app.model_storage import ENTRIES, ModelStorage
from scripts import prepare_sensevoice as installer


class ShortStorageTests(unittest.TestCase):
    def setUp(self) -> None:
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()
        values = {entry.config_key: self.root / "models" / entry.relative_path for entry in ENTRIES}
        values.update(zh_en_engine="quickmt", zh_en_dir=self.root / "models/marian/zh-en-ct2",
                      whisper_model="missing-test-model")
        self.config = SimpleNamespace(**values)
        self.storage = ModelStorage(self.root, self.config)
        self.path = self.config.sensevoice_model_dir

    def install_files(self) -> None:
        self.path.mkdir(parents=True)
        for name in installer.FILES:
            (self.path / name).write_bytes(b"test")

    def test_inventory_delete_and_reinstall_opt_out(self) -> None:
        self.install_files()
        item = next(x for x in self.storage.inventory()["models"] if x["id"] == "sensevoice")
        self.assertEqual(item["stage"], "stt")
        self.assertTrue(item["installed"] and item["removable"])
        self.storage.delete("sensevoice")
        self.assertFalse(self.path.exists())
        self.assertEqual(self.storage.removed_ids(), {"sensevoice"})
        self.assertEqual(self.storage.check_sensevoice_install(), self.path)
        self.storage.allow_prepare({"sensevoice"})
        self.assertFalse(self.storage.removed_ids())

    def test_custom_linked_and_partial_locations_are_protected(self) -> None:
        self.install_files()
        self.config.sensevoice_model_dir = self.root / "custom"
        with self.assertRaisesRegex(ValueError, "custom"):
            self.storage.check_sensevoice_install()
        with self.assertRaisesRegex(ValueError, "custom"):
            self.storage.delete("sensevoice")
        self.config.sensevoice_model_dir = self.path
        (self.path / "tokens.txt").unlink()
        with self.assertRaisesRegex(ValueError, "incomplete"):
            self.storage.check_sensevoice_install()
        (self.path / "tokens.txt").symlink_to(self.root / "outside")
        with self.assertRaisesRegex(ValueError, "symbolic link"):
            self.storage.check_sensevoice_install()

    def test_installer_never_overwrites_existing_files(self) -> None:
        self.install_files()
        with patch.object(installer, "_download") as download:
            self.assertFalse(installer.prepare_sensevoice(self.path))
            download.assert_not_called()
        self.assertEqual((self.path / "model.int8.onnx").read_bytes(), b"test")
        (self.path / "tokens.txt").unlink()
        with self.assertRaisesRegex(ValueError, "incomplete"):
            installer.prepare_sensevoice(self.path)

    def test_archive_allowlist_and_incomplete_archive(self) -> None:
        archive = self.root / "test.tar.bz2"
        with tarfile.open(archive, "w:bz2") as bundle:
            for name in (*installer.FILES, "../../escape"):
                info = tarfile.TarInfo(f"{installer.ARCHIVE_ROOT}/{name}")
                info.size = 4
                bundle.addfile(info, io.BytesIO(b"test"))
        destination = self.root / "extracted"
        installer._extract(archive, destination)
        self.assertEqual({p.name for p in destination.iterdir()}, set(installer.FILES))
        with tarfile.open(archive, "w:bz2") as bundle:
            info = tarfile.TarInfo(f"{installer.ARCHIVE_ROOT}/model.int8.onnx")
            info.type = tarfile.SYMTYPE
            info.linkname = "/outside"
            bundle.addfile(info)
        with self.assertRaisesRegex(ValueError, "Invalid"):
            installer._extract(archive, self.root / "invalid")

    def test_download_checks_pinned_digest(self) -> None:
        data = b"test archive"
        with patch.object(installer.urllib.request, "urlopen", return_value=io.BytesIO(data)), \
             patch.object(installer, "SHA256", hashlib.sha256(data).hexdigest()):
            installer._download(self.root / "valid")
        with patch.object(installer.urllib.request, "urlopen", return_value=io.BytesIO(data)):
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                installer._download(self.root / "invalid")


class ShortSetupTests(unittest.IsolatedAsyncioTestCase):
    async def test_ordinary_setup_does_not_download_optional_model(self) -> None:
        status = {"stt": "ready after first use", "streaming_stt": "ready",
                  "translation_en_zh": "ready", "translation_zh_en": "ready",
                  "tts": "loads on first speech", "tts_fast": "loads on first speech",
                  "gigaam": "ready"}
        models = SimpleNamespace(status=lambda: status, warmup=lambda *a, **kw: None)
        setup = ModelSetup(models, SimpleNamespace(removed_ids=lambda: set()))
        with patch("app.short_recognizer.short_recognizer.available", return_value=True), \
             patch("app.short_recognizer.short_recognizer.warmup", side_effect=RuntimeError("bad")), \
             patch("app.model_setup.logger.exception"), \
             patch.object(installer, "prepare_sensevoice") as install:
            await setup.start("both", automatic=True)
            await setup._task
        install.assert_not_called()
        self.assertEqual(setup.status()["state"], "ready")

    async def test_endpoint_rejects_busy_and_foreign_origin(self) -> None:
        from fastapi import HTTPException
        from starlette.requests import Request
        from app import api

        def request(origin: str = "") -> Request:
            return Request({"type": "http", "headers": [(b"origin", origin.encode())] if origin else []})

        with patch.object(api, "runtime", SimpleNamespace(is_active=True)):
            with self.assertRaises(HTTPException) as busy:
                await api.download_models(api.DownloadModelsRequest(ids=["sensevoice"]), request())
            self.assertEqual(busy.exception.status_code, 409)
            with self.assertRaises(HTTPException) as foreign:
                await api.download_models(api.DownloadModelsRequest(ids=["tts"]), request("https://example.com"))
            self.assertEqual(foreign.exception.status_code, 403)
