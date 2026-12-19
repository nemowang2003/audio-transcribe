import contextlib
import io
import sys
import tempfile
import unittest
import wave
from array import array
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import audio_transcribe as cli
from audio_transcribe.sdk import Transcriber, compute_type_for


class TranscribeTests(unittest.TestCase):
    def test_runtime_decodes_and_resamples_audio_without_loading_model(self):
        from faster_whisper.audio import decode_audio

        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "录音.wav"
            with wave.open(str(path), "wb") as output:
                output.setnchannels(1)
                output.setsampwidth(2)
                output.setframerate(8000)
                output.writeframes(array("h", [1000] * 8000).tobytes())
            samples = decode_audio(str(path), sampling_rate=16000)

        self.assertEqual(samples.shape, (16000,))
        self.assertGreater(float(samples.max()), 0)

    def test_default_requires_cuda_and_never_falls_back(self):
        args = cli.build_parser().parse_args(["transcribe", "a.wav"])
        self.assertEqual(args.device, "cuda")
        with patch.dict(
            "sys.modules", {"ctranslate2": SimpleNamespace(get_cuda_device_count=lambda: 0)}
        ):
            with self.assertRaisesRegex(RuntimeError, "explicitly use --device cpu"):
                compute_type_for()
        self.assertEqual(compute_type_for("cpu"), "int8")

    def test_explicit_compute_type_is_checked(self):
        runtime = SimpleNamespace(
            get_cuda_device_count=lambda: 1, get_supported_compute_types=lambda _: {"float16"}
        )
        with (
            patch.dict("sys.modules", {"ctranslate2": runtime}),
            patch("ctypes.CDLL"),
        ):
            for mode in ("auto", "default"):
                self.assertEqual(compute_type_for("cuda", mode), mode)
                self.assertEqual(compute_type_for("cpu", mode), mode)
            self.assertEqual(compute_type_for(), "float16")
            with self.assertRaisesRegex(RuntimeError, "unsupported CUDA compute type"):
                compute_type_for("cuda", "int8")

    def test_sdk_consumes_segments_and_releases_model(self):
        calls = {}

        class Model:
            def __init__(self, model, **kwargs):
                calls["init"] = (model, kwargs)

            def transcribe(self, path, **kwargs):
                calls["options"] = kwargs
                return iter([SimpleNamespace(start=0, end=1.25, text=" 日本語 ")]), SimpleNamespace(
                    language="ja"
                )

        with tempfile.TemporaryDirectory() as temp:
            audio = Path(temp) / "录音.wav"
            audio.touch()
            with (
                patch.dict("sys.modules", {"faster_whisper": SimpleNamespace(WhisperModel=Model)}),
                patch("audio_transcribe.sdk.resolve", return_value=Path("/model")),
            ):
                with Transcriber(device="cpu") as engine:
                    result = engine.transcribe(
                        audio, language="ja", condition_on_previous_text=False
                    )
                self.assertIsNone(engine._model)
                self.assertEqual(calls["init"][1]["compute_type"], "int8")
                self.assertFalse(calls["options"]["condition_on_previous_text"])
                self.assertEqual(result.segments[0].text, "日本語")
                self.assertIn("00:00:01,250", cli.render(result, "srt"))
                with self.assertRaisesRegex(RuntimeError, "closed"):
                    engine.transcribe(audio)

    def test_missing_file_does_not_load_runtime(self):
        with self.assertRaisesRegex(ValueError, "does not exist"):
            cli.transcribe("missing.wav")

    def test_cli_output(self):
        with tempfile.TemporaryDirectory() as temp:
            output = Path(temp) / "text.txt"
            args = cli.build_parser().parse_args(
                ["transcribe", "a.wav", "-o", str(output), "--timestamps"]
            )
            result = cli.Transcript((cli.Segment(0, 1.25, "你好"),), "zh")
            with (
                patch("audio_transcribe.transcribe", return_value=result),
                contextlib.redirect_stderr(io.StringIO()),
            ):
                self.assertEqual(cli.run(args), 0)
            self.assertEqual(output.read_text(), "[00:00:00.000 -> 00:00:01.250] 你好\n")

    def test_cli_rejects_output_aliasing_input_before_transcription(self):
        with tempfile.TemporaryDirectory() as temp:
            audio = Path(temp) / "original.wav"
            audio.write_bytes(b"original recording")
            link = Path(temp) / "output.txt"
            link.hardlink_to(audio)
            with audio.open("rb") as handle:
                outputs = [audio, link]
                fd_link = Path(f"/proc/self/fd/{handle.fileno()}")
                if fd_link.is_symlink():
                    outputs.append(fd_link)
                for output in outputs:
                    args = cli.build_parser().parse_args(
                        ["transcribe", str(audio), "-o", str(output)]
                    )
                    with self.subTest(output=output), patch.object(cli, "transcribe") as run:
                        with self.assertRaisesRegex(ValueError, "same file"):
                            cli.run(args)
                        run.assert_not_called()
                        self.assertEqual(audio.read_bytes(), b"original recording")

    def test_unsupported_cpu_type_fails_before_model_resolution(self):
        runtime = SimpleNamespace(get_supported_compute_types=lambda _: {"int8"})
        with (
            patch.dict(
                "sys.modules",
                {"ctranslate2": runtime, "faster_whisper": SimpleNamespace(WhisperModel=object)},
            ),
            patch("audio_transcribe.sdk.resolve") as resolve,
        ):
            with self.assertRaisesRegex(RuntimeError, "unsupported CPU compute type"):
                Transcriber(device="cpu", compute_type="float16")
            resolve.assert_not_called()

    @unittest.skipUnless(sys.platform.startswith("linux"), "Linux CUDA runtime")
    def test_missing_cublas_fails_before_model_resolution(self):
        runtime = SimpleNamespace(
            get_cuda_device_count=lambda: 1, get_supported_compute_types=lambda _: {"float16"}
        )
        with (
            patch.dict(
                "sys.modules",
                {"ctranslate2": runtime, "faster_whisper": SimpleNamespace(WhisperModel=object)},
            ),
            patch("ctypes.CDLL", side_effect=OSError("missing libcublas")),
            patch("audio_transcribe.sdk.resolve") as resolve,
        ):
            with self.assertRaisesRegex(RuntimeError, "libcublas"):
                Transcriber()
            resolve.assert_not_called()

    def test_model_commands_use_explicit_cache(self):
        for command in ("download", "check"):
            args = cli.build_parser().parse_args(
                ["models", command, "tiny", "--model-cache", "/other"]
            )
            with (
                patch.object(cli.models, "resolve") as resolve,
                contextlib.redirect_stdout(io.StringIO()),
            ):
                self.assertEqual(cli.run(args), 0)
                resolve.assert_called_once_with(
                    "tiny", root=Path("/other"), download=command == "download", force=False
                )

    def test_check_reports_requested_compute_type_and_cache(self):
        args = cli.build_parser().parse_args(
            ["check", "--device", "cpu", "--compute-type", "auto", "--model-cache", "/other"]
        )
        with contextlib.redirect_stdout(io.StringIO()) as output:
            self.assertEqual(cli.run(args), 0)
        self.assertIn("device=cpu; compute=auto; cache=/other", output.getvalue())
