"""Whisper models: persistent registrations and application-owned weights."""

import json
import os
import tempfile
from pathlib import Path

from filelock import FileLock

DEFAULT_MODEL = "large-v3"


def cache_dir() -> Path:
    return Path(
        os.environ.get(
            "AUDIO_TRANSCRIBE_CACHE_DIR",
            Path(os.environ.get("XDG_DATA_HOME", Path.home() / ".local/share"))
            / "audio-transcribe"
            / "models",
        )
    ).expanduser()


def registry_path() -> Path:
    return (
        Path(os.environ.get("XDG_CONFIG_HOME", Path.home() / ".config"))
        / "audio-transcribe"
        / "models.json"
    )


def registered_models() -> dict[str, str]:
    path = registry_path()
    if not path.exists():
        return {}
    entries = _read_json(path)
    if not isinstance(entries, dict) or not all(
        isinstance(value, str) and Path(value).expanduser().is_absolute()
        for value in entries.values()
    ):
        raise ValueError(
            f"invalid model registry {path}: expected aliases mapped to absolute paths"
        )
    return entries


def _read_json(path: Path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except ValueError as error:
        raise ValueError(f"invalid JSON in {path}: {error}") from error


def validate_model(path: Path) -> Path:
    """Check the local files without loading the model or fetching a tokenizer."""
    weights = path / "model.bin"
    for file in (weights, path / "config.json", path / "tokenizer.json"):
        if not file.is_file():
            raise ValueError(f"incomplete Whisper model: missing {file}")

    # CTranslate2 stores the binary version, length-prefixed spec name,
    # revision and variable count before the tensors.
    with weights.open("rb") as handle:
        header = handle.read(26)
    if len(header) < 26 or header[4:18] != b"\x0c\0WhisperSpec\0" or weights.stat().st_size <= 26:
        raise ValueError(f"invalid CTranslate2 Whisper weights: {weights}")

    for name in ("config.json", "tokenizer.json", "preprocessor_config.json"):
        file = path / name
        if name == "preprocessor_config.json" and not file.exists():
            continue
        data = _read_json(file)
        if (
            not isinstance(data, dict)
            or not data
            or (name == "tokenizer.json" and not data.get("model"))
        ):
            raise ValueError(f"invalid Whisper model file: {file}")

    vocabulary = path / "vocabulary.json"
    if vocabulary.is_file():
        tokens = _read_json(vocabulary)
        if (
            not isinstance(tokens, list)
            or not tokens
            or not all(isinstance(t, str) for t in tokens)
        ):
            raise ValueError(f"invalid Whisper vocabulary: {vocabulary}")
    else:
        text = path / "vocabulary.txt"
        if not text.is_file() or not text.stat().st_size:
            raise ValueError(f"incomplete Whisper model: missing {vocabulary} or vocabulary.txt")
    return path.resolve()


def register(name: str, path: Path) -> Path:
    path = validate_model(path.expanduser())
    target = registry_path()
    target.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(str(target) + ".lock"):
        models = registered_models()
        models[name] = str(path)
        temporary = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                dir=target.parent,
                prefix=target.name + ".",
                suffix=".tmp",
                delete=False,
            ) as handle:
                temporary = Path(handle.name)
                handle.write(json.dumps(models, indent=2) + "\n")
            temporary.replace(target)
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)
    return path


def resolve(
    model: str = DEFAULT_MODEL,
    *,
    root: Path | None = None,
    download: bool = True,
    force: bool = False,
) -> Path:
    if force and not download:
        raise ValueError("cannot force a download in offline mode")
    source = registered_models().get(model, model)
    path = Path(source).expanduser()
    if path.is_dir():
        if force:
            raise ValueError("--force requires a remote model ID, not a local directory or alias")
        return validate_model(path)
    if path.is_absolute() or source.startswith(("./", "../", "~")):
        raise ValueError(f"Whisper model directory does not exist: {source}")

    from huggingface_hub import snapshot_download

    if "/" in source:
        repo_id = source
    else:
        # faster-whisper exposes no public name-to-repo lookup without downloading.
        from faster_whisper.utils import _MODELS

        if source not in _MODELS:
            raise ValueError(f"unknown Whisper model: {source}; use a supported size or org/repo")
        repo_id = _MODELS[source]

    snapshot = snapshot_download(
        repo_id,
        cache_dir=str(root or cache_dir()),
        local_files_only=not download,
        force_download=force,
        allow_patterns=[
            "config.json",
            "preprocessor_config.json",
            "model.bin",
            "tokenizer.json",
            "vocabulary.*",
        ],
    )
    return validate_model(Path(snapshot))
