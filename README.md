# audio-transcribe

Whisper model management, transcription CLI and Python SDK. Defaults to CUDA;
CPU is allowed only with `--device cpu` (SDK: `device="cpu"`). Missing CUDA fails
before downloading a model. CUDA defaults to float16 and CPU defaults to int8.
Use `--compute-type auto` or `default` to delegate selection to CTranslate2.
`check` accepts the same device and compute options as transcription. It checks
device support and, on Linux with CUDA, whether the locked wheel can load
cuBLAS 12. It does not run inference.

```sh
audio-transcribe input.m4a --language ja --vad --format srt -o output.srt
audio-transcribe models download large-v3
audio-transcribe models import large-v3 /path/to/ctranslate2/snapshot
audio-transcribe models check large-v3
audio-transcribe models list
audio-transcribe check --compute-type auto
```

Choose an output distinct from the input. The CLI rejects paths that refer to
the same file, including symbolic links and hard links.

## Model management

Models use `${XDG_DATA_HOME:-~/.local/share}/audio-transcribe/models`, overridden by
`AUDIO_TRANSCRIBE_CACHE_DIR`. Pass `--model-cache DIR` to override both for a
single invocation of `transcribe`, `check`, `models download` or `models check`.

```sh
audio-transcribe models download tiny --model-cache ./weights
audio-transcribe models check tiny --model-cache ./weights
audio-transcribe input.wav --model tiny --model-cache ./weights --device cpu
```

Imported model aliases are saved
in `${XDG_CONFIG_HOME:-~/.config}/audio-transcribe/models.json`; files remain in
place. `--model` also accepts a local directory or a Hugging Face model ID.
`models list` lists registered aliases; `models check` also resolves downloaded
models offline. Aliases take precedence over built-in model names. Use
`models download Systran/faster-whisper-large-v3 --force` to refresh the remote
snapshot if `large-v3` names an imported model. This leaves the alias unchanged.
`--force` rejects local directories and imported aliases.

Import, lookup and transcription check the CTranslate2 Whisper header,
`config.json`, `tokenizer.json` and `vocabulary.json` or `vocabulary.txt`.
Include the tokenizer in local models so inference can start offline. These
checks do not read every tensor or establish the integrity of all weights.

Downloads retain the Hugging Face `blobs` / `snapshots` layout
inside this persistent model directory, including snapshot revisions.
To migrate an existing installation, stop active transcriptions and move the whole
`~/.cache/faster-whisper/models` directory to the new location, preserving links.
Update any imported aliases in `models.json` that point into the old directory;
aliases for external model directories remain unchanged. No models are moved automatically.

## Python SDK

```python
from audio_transcribe import Transcriber

with Transcriber("large-v3") as engine:
    result = engine.transcribe(
        "input.mp3", language="ja", vad_filter=True, condition_on_previous_text=False
    )
    for segment in result.segments:
        print(segment.start, segment.end, segment.text)
```

`transcribe()` is a convenience function for one file. Reuse a `Transcriber` for a
batch. `close()` releases the model reference; this SDK does not reserve the GPU
or coordinate with other applications. Model runtime imports are lazy.

## Installation and packaging

Use `uv sync` / `uv run audio-transcribe`. On NixOS, enter `nix develop` for CPU
or `nix develop .#cuda` for CUDA on x86_64 Linux. The CUDA shell includes the
same runtime libraries and driver search paths as the packaged CUDA command.

```sh
nix develop .#cuda -c uv run --locked audio-transcribe check
nix develop -c uv run --locked audio-transcribe check --device cpu
```

On Nix, `nix run .#cuda` includes CUDA
runtime libraries; `nix run . -- … --device cpu` uses the portable CPU build.
CUDA packaging currently supports x86_64 Linux, including NixOS WSL. The flake
exports `lib.mkPackage { pkgs; python; cudaSupport; }` using the caller's Python
version (Python 3.14 by default).

The CUDA package, `nix develop .#cuda` and downstream calls to
`lib.mkPackage { inherit pkgs; cudaSupport = true; }` all use
`pkgs.cudaPackages_12` for the locked CTranslate2 wheel. The caller can keep
CUDA 13 as its system default. Enable unfree packages in the calling package
set and provide an NVIDIA driver on the host. Building the CUDA wrapper
checks that cuBLAS loads from its packaged libraries without needing a GPU.

The package's `virtualenv` attribute provides a Python
interpreter with the SDK and all runtime dependencies; `sdk` and `pythonSet`
expose the underlying pyproject.nix package and package set.
Nix packaging uses uv2nix to read `pyproject.toml` and `uv.lock`, preferring the
locked wheels. The `build` dependency group also locks `uv_build`; keep its
version range aligned with `[build-system].requires`. Both uv and Nix therefore use the same Python dependency versions
and source hashes. `flake.lock` pins nixpkgs, uv2nix, pyproject.nix, and the build
system packages; these inputs share nixpkgs and pyproject.nix through `follows`.

After changing Python dependencies, run `uv lock` and `nix flake check`.
Update Nix tooling with `nix flake update`, then run `uv lock --check` and
`nix flake check` again. Commit the relevant lockfile changes together.
`nix flake check` checks that `uv.lock` matches the project metadata, runs unit
tests with the locked Nix environment, and imports the native runtime modules.
Other systems can use explicit CPU; other acceleration
backends are not implemented yet.

Run `nix flake check`, `nix build .#cuda`, or source unit tests:
`uv run python -m unittest discover -s tests`.

## Development checks

Development uses Python 3.14 (see `.python-version`) and a uv-managed `.venv`.
Ruff, ty, pre-commit and the build backend are pinned in `uv.lock`. The default
`dev` and `build` groups are installed by both `uv sync` and `uv run`:

```sh
uv sync --locked
uv run --locked pre-commit install
uv run --locked pre-commit run --all-files
```

`pre-commit install` is needed once per clone; subsequent commits run the hooks
automatically. All hooks use the project's locked tools through uv, including
ty. `--all-extras` selects optional runtime features, not dependency groups;
these projects do not need it for development checks.

`.envrc` and direnv are optional conveniences. If Python 3.14 and uv are already
available, the commands above work directly. On NixOS, use the appropriate
development shell above for the interpreter and native libraries.
The shell supplies tools and libraries; it does not create or sync `.venv`.
If Nix garbage collection removes the interpreter behind an old `.venv`, rerun
`uv sync --locked` with the current Python available.

To build with the exact backend installed from the lockfile, use:

```sh
uv build --python .venv/bin/python --no-build-isolation --force-pep517
```

The backend in the `build` group is not automatically the backend used by an
isolated build or uv's bundled fast path. Nix builds independently provide the
locked backend and force PEP 517. Development tools are excluded from production
Nix environments.

GitHub Actions checks the locked Python environment, lint, formatting, types,
offline unit tests, Python packaging and the Nix CPU build on pushes and pull
requests. CUDA inference requires a separate run on a GPU host.
