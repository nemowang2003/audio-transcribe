import multiprocessing
import tempfile
import time
import unittest
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from unittest.mock import patch

from audio_transcribe import models


def make_model(path: Path) -> Path:
    path.mkdir(exist_ok=True)
    (path / "model.bin").write_bytes(b"\x06\0\0\0\x0c\0WhisperSpec\0" + b"\x01\0\0\0" * 3)
    (path / "config.json").write_text('{"suppress_ids": []}')
    (path / "tokenizer.json").write_text('{"model": {"type": "BPE"}}')
    (path / "vocabulary.json").write_text('["token"]')
    return path


def register_in_process(target: Path, model: Path, name: str) -> None:
    read = models.registered_models

    def slow_read():
        result = read()
        time.sleep(0.03)
        return result

    with (
        patch.object(models, "registry_path", return_value=target),
        patch.object(models, "registered_models", side_effect=slow_read),
    ):
        models.register(name, model)


class ModelTests(unittest.TestCase):
    def test_model_directory_uses_persistent_data_and_preserves_override(self):
        with patch.dict(
            "os.environ", {"XDG_DATA_HOME": "/data", "XDG_CACHE_HOME": "/cache"}, clear=True
        ):
            self.assertEqual(models.cache_dir(), Path("/data/audio-transcribe/models"))
            with patch.dict("os.environ", {"AUDIO_TRANSCRIBE_CACHE_DIR": "/custom/models"}):
                self.assertEqual(models.cache_dir(), Path("/custom/models"))
        with patch.dict("os.environ", {}, clear=True):
            self.assertEqual(
                models.cache_dir(), Path.home() / ".local/share/audio-transcribe/models"
            )

    def test_import_reuses_files_without_copy(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            model = make_model(root / "existing")
            with patch(
                "audio_transcribe.models.registry_path", return_value=root / "registry.json"
            ):
                models.register("large-v3", model)
                self.assertEqual(models.resolve("large-v3", download=False), model)
                self.assertEqual(models.registered_models()["large-v3"], str(model))

    def test_reject_incomplete_import(self):
        with tempfile.TemporaryDirectory() as temp:
            with self.assertRaisesRegex(ValueError, "incomplete Whisper model"):
                models.register("bad", Path(temp))

    def test_cached_models_require_all_model_files(self):
        with tempfile.TemporaryDirectory() as temp:
            snapshot = Path(temp)
            (snapshot / "config.json").write_text("{}")
            for download in (False, True):
                with (
                    self.subTest(download=download),
                    patch.object(models, "registered_models", return_value={}),
                    patch("huggingface_hub.snapshot_download", return_value=str(snapshot)) as fetch,
                ):
                    with self.assertRaisesRegex(ValueError, "incomplete Whisper model"):
                        models.resolve("large-v3", download=download)
                    make_model(snapshot)
                    self.assertEqual(models.resolve("large-v3", download=download), snapshot)
                    self.assertEqual(fetch.call_args.kwargs["local_files_only"], not download)
                    (snapshot / "model.bin").unlink()

    def test_concurrent_imports_preserve_all_registrations(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            model = make_model(root / "model")
            target = root / "registry.json"
            names = [f"model-{i}" for i in range(12)]
            with ProcessPoolExecutor(
                max_workers=4, mp_context=multiprocessing.get_context("spawn")
            ) as pool:
                futures = [pool.submit(register_in_process, target, model, name) for name in names]
                for future in futures:
                    future.result(timeout=30)
            with patch.object(models, "registry_path", return_value=target):
                self.assertEqual(models.registered_models(), dict.fromkeys(names, str(model)))
            self.assertEqual(list(root.glob("*.tmp")), [])

    def test_failed_replace_keeps_registry_and_cleans_temporary_file(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            model = make_model(root / "model")
            target = root / "registry.json"
            with patch.object(models, "registry_path", return_value=target):
                models.register("existing", model)
                with patch.object(Path, "replace", side_effect=OSError("write failed")):
                    with self.assertRaisesRegex(OSError, "write failed"):
                        models.register("new", model)
                self.assertEqual(models.registered_models(), {"existing": str(model)})
            self.assertEqual(list(root.glob("*.tmp")), [])

    def test_corrupt_or_incomplete_models_are_rejected_before_registration_and_use(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            target = root / "registry.json"
            for filename, contents in (
                ("model.bin", b""),
                ("model.bin", b"not a model" * 10),
                ("config.json", b"{}"),
                ("config.json", b"{"),
                ("tokenizer.json", None),
                ("tokenizer.json", b"[]"),
                ("vocabulary.json", None),
                ("vocabulary.json", b"[]"),
            ):
                with (
                    self.subTest(filename=filename, contents=contents),
                    patch.object(models, "registry_path", return_value=target),
                ):
                    model = make_model(root / "model")
                    if contents is None:
                        (model / filename).unlink()
                    else:
                        (model / filename).write_bytes(contents)
                    with self.assertRaisesRegex(ValueError, filename):
                        models.register("broken", model)
                    self.assertFalse(target.exists())
                    with self.assertRaisesRegex(ValueError, filename):
                        models.resolve(str(model), download=False)

    def test_bad_registry_is_reported_without_overwriting_it(self):
        with tempfile.TemporaryDirectory() as temp:
            target = Path(temp) / "models.json"
            model = make_model(Path(temp) / "model")
            for data in ("[]", "{", '{"name": null}', '{"name": ""}', '{"name": "org/repo"}'):
                with (
                    self.subTest(data=data),
                    patch.object(models, "registry_path", return_value=target),
                ):
                    target.write_text(data)
                    with self.assertRaisesRegex(ValueError, "models.json"):
                        models.resolve("name", download=False)
                    with self.assertRaisesRegex(ValueError, "models.json"):
                        models.register("new", model)
                    self.assertEqual(target.read_text(), data)

    def test_force_download_fetches_once_from_a_cold_cache(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            snapshot = make_model(root / "snapshot")
            for name, repo in (
                ("large-v3", "Systran/faster-whisper-large-v3"),
                ("org/repo", "org/repo"),
            ):
                with (
                    self.subTest(name=name),
                    patch.object(models, "registered_models", return_value={}),
                    patch("huggingface_hub.snapshot_download", return_value=str(snapshot)) as fetch,
                ):
                    self.assertEqual(models.resolve(name, root=root, force=True), snapshot)
                    fetch.assert_called_once()
                    self.assertEqual(fetch.call_args.args[0], repo)
                    self.assertTrue(fetch.call_args.kwargs["force_download"])
                    self.assertEqual(fetch.call_args.kwargs["cache_dir"], str(root))

    def test_force_rejects_local_sources_and_offline_mode(self):
        with tempfile.TemporaryDirectory() as temp:
            model = make_model(Path(temp))
            with (
                patch.object(models, "registered_models", return_value={"large-v3": str(model)}),
                patch("huggingface_hub.snapshot_download") as fetch,
            ):
                for source in ("large-v3", str(model)):
                    with self.subTest(source=source), self.assertRaisesRegex(ValueError, "remote"):
                        models.resolve(source, force=True)
                with self.assertRaisesRegex(ValueError, "offline"):
                    models.resolve("org/repo", force=True, download=False)
                fetch.assert_not_called()
