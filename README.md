# local-photo-sorter

A local-first CLI that classifies images with OpenCLIP and copies them into category folders. Original files are never moved by sorting. Sorting is a dry-run unless `--apply` is supplied.

## Features

- Local CLIP inference with ViT-L/14 by default and optional ViT-B/32.
- CPU and NVIDIA CUDA device selection.
- Eight prompt-based categories.
- Resumable sorting backed by an append-only JSONL manifest.
- Collision-safe destination naming and no-overwrite copies.
- Streaming SHA-256 duplicate detection with deterministic keeper selection.
- Error details written to `sorter_errors.log`.
- Lazy PyTorch/OpenCLIP imports so tests and the CI job do not install the GPU stack.

## Requirements and installation

Python 3.11 is supported by the pinned dependency set.

```bash
python -m venv .venv
# Linux/macOS
source .venv/bin/activate
# Windows PowerShell
.venv\Scripts\Activate.ps1

python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip install -e . --no-deps
```

The default `torch==2.5.1` and `torchvision==0.20.1` pins match the CUDA 12.1 PyTorch wheel pair. For CUDA 12.1, install the matching PyTorch wheels using:

```bash
python -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
```

Then install the remaining runtime requirements without replacing that PyTorch build:

```bash
python -m pip install Pillow==13.0.0 pillow-heif==1.9.0 open-clip-torch==3.3.0
```

OpenCLIP may download model weights on first inference. The application does not send local image bytes to a remote inference service. Do not commit model weights or personal photos.

## CLI

Without arguments, `python main.py` opens the interactive menu. The explicit subcommands are:

### Sort

```bash
python main.py sort --input "./photos" --output "./sorted" --dry-run
python main.py sort --input "./photos" --output "./sorted" --apply
```

Dry-run is the default. `--apply` performs copies and appends completed or failed records to the manifest. The model defaults to `ViT-L-14`; use `--model ViT-B-32` or `--device cpu|cuda|auto` to override.

### Resume / Find missing

```bash
python main.py resume --input "./photos" --output "./sorted" --apply
```

`resume` and the interactive menu's “Find missing” action use `<output>/.sorter_manifest.jsonl`. A source is skipped only when the latest manifest record has status `ok`, the absolute source path and its size/`mtime_ns` still match, and the recorded destination exists. Failed records and files without a valid successful record are retried.

The manifest is JSONL and is flushed after each classification batch. A damaged final line is ignored during reading so an interrupted run can resume. Older output folders without a manifest are checked after classification: a destination with the same filename, size, and `mtime_ns` is adopted into the manifest without copying again.

If two different source files map to the same category and filename, the sorter uses a short SHA-256 content suffix (and a source-path suffix for a further collision). Existing files are never overwritten. The output directory must be separate from the input directory in both directions; it is also excluded from scanning.

### Dedupe

```bash
python main.py dedupe --output "./sorted" --dry-run
python main.py dedupe --output "./sorted" --apply
```

Dry-run is the default and does not change the filesystem. It prints duplicate groups, the keeper, and potential space savings. Actual deletion requires `--apply` and then an interactive exact `yes` confirmation. Deletion is permanent; inspect every listed path and keep an independent backup. The keeper is chosen by oldest `mtime_ns`, then shortest path, then lexical path. Zero-byte files are excluded. SHA-256 is streamed in 1 MiB chunks; it is selected over MD5 to avoid relying on a collision-weakened digest for file identity.

A warning is printed when the dedupe target is the input directory or does not resemble a category output tree / contains files directly at its root. Dedupe should normally target the sorter output, not original photo archives.

## Manifest and errors

- Manifest: `<output>/.sorter_manifest.jsonl`
- Error log: `<output>/sorter_errors.log`
- Manifest fields: absolute `src`, `size`, `mtime_ns`, `category`, `dest`, `status` (`ok` or `failed`), and `error`.
- Failed files are logged with their path and cause; the CLI prints failed counts and the log path.
- Sorting copies files with metadata preservation. It never removes originals.
- CUDA out-of-memory errors trigger cache cleanup and recursive batch-size reduction. A file still failing at batch size one is recorded as failed.

## Tests

The test suite uses synthetic images and temporary directories. It does not load CLIP, use a GPU, access personal photo folders, or make network requests.

```bash
python -m pip install -r requirements-dev.txt
ruff check .
pytest
```

CI runs Ruff and pytest on Python 3.11. The development requirements intentionally exclude PyTorch and OpenCLIP.

## Limitations and owner checklist

Real CLIP inference on the owner's GPU is not part of CI. Before using the tool on a valuable archive:

1. Run `sort --apply` against a disposable sample of approximately 20 images in different supported formats, including HEIC.
2. Run the same sort command again and confirm that it creates zero additional copies.
3. Run `dedupe --dry-run` and inspect the keeper/removal groups before considering any confirmed deletion.
4. Keep a separate backup before using `dedupe --apply`.

Classification is prompt-based and may be incorrect. Exact duplicate detection finds byte-identical files only. HEIC support depends on the platform codec wheel. Filesystem semantics, permissions, and free space can affect copy operations.

## License

MIT. See [LICENSE](LICENSE).
