# local-photo-sorter

A local-first command-line application that classifies images with OpenCLIP and copies them into category directories. Source files are never moved or deleted. File-writing operations are disabled by default and never overwrite an existing destination.

## Features

- Local image classification using OpenCLIP and PyTorch.
- CPU and NVIDIA CUDA inference.
- Eight configurable prompt-based categories.
- Dry-run by default; copying requires `--apply` and explicit confirmation.
- Collision-safe copy operations. Existing files are never overwritten.
- Exact duplicate reporting using streaming SHA-256 hashes.
- Per-file error reporting and batch summaries.
- Symbolic links are excluded from source scans.
- No photo or EXIF upload to a remote service.

## Supported Formats

JPEG, PNG, WebP, BMP, GIF, HEIC, and HEIF. Animated formats are classified using their first frame. Actual decoding support depends on the installed Pillow and pillow-heif versions.

## Classification Rules

The classifier compares an image embedding with text-prompt embeddings for these categories:

| Category | Prompt intent |
| --- | --- |
| `people` | People, portraits, selfies, and groups |
| `docs` | Documents, receipts, and handwriting |
| `memes` | Memes and humorous images |
| `screenshots` | App, desktop, and website screenshots |
| `animals` | Pets and wildlife |
| `landscapes` | Nature, scenery, mountains, and sunsets |
| `food` | Meals, dishes, and drinks |
| `other` | General objects and fallback content |

The category with the highest cosine similarity is selected. This is zero-shot classification, not a guarantee of semantic correctness. Prompt definitions and category order are fixed in `classifier.py`.

Classification uses image pixels only. The application does not extract EXIF timestamps or use file dates, so timezone conversion and date-based fallback rules do not apply. Images are decoded to RGB; GIF uses its first frame. Copy operations preserve source filesystem metadata with `copystat`, including timestamps and available permission bits. EXIF data embedded in the image file remains unchanged because the original file bytes are copied.

## Installation

Python 3.11 or newer is required.

Create and activate a virtual environment, then install the package and AI dependencies:

```bash
python -m venv .venv
# Linux/macOS
source .venv/bin/activate
# Windows PowerShell
.venv\Scripts\Activate.ps1

python -m pip install --upgrade pip
python -m pip install -e ".[ai]"
```

For NVIDIA CUDA, install the PyTorch build that matches the host's CUDA setup before or instead of installing the generic PyTorch dependency. See the [official PyTorch installation selector](https://pytorch.org/get-started/locally/).

The first classifier run may download model weights through OpenCLIP. Photos and EXIF metadata are not sent to OpenAI, model hosts, or any other remote service.

## Quick Start

Preview classification and planned copies. This command does not create output files and prints every planned source-to-destination path:

```bash
local-photo-sorter sort ./photos ./sorted --device auto
```

Apply the copy plan after reviewing the preview:

```bash
local-photo-sorter sort ./photos ./sorted --apply
```

The application asks for the exact confirmation `yes`. For scripted use, `--yes` skips the prompt:

```bash
local-photo-sorter sort ./photos ./sorted --apply --yes --verbose
```

Report exact duplicates without modifying any files:

```bash
local-photo-sorter duplicates ./photos
```

## CLI Reference

### sort

```text
local-photo-sorter sort SOURCE DESTINATION
    [--model {ViT-B-32,ViT-L-14}]
    [--device {auto,cpu,cuda}]
    [--apply]
    [--yes]
    [--verbose]
```

| Argument | Description |
| --- | --- |
| `SOURCE` | Existing directory to scan recursively |
| `DESTINATION` | Separate output directory; cannot be inside source |
| `--model` | OpenCLIP model; default: `ViT-B-32` |
| `--device` | `auto`, `cpu`, or `cuda`; default: `auto` |
| `--apply` | Enable copy operations. Without it, the command is a dry-run |
| `--yes` | Skip interactive confirmation; only meaningful with `--apply` |
| `--verbose` | Print successful and already-present operations |

### duplicates

```text
local-photo-sorter duplicates SOURCE
```

Scans supported regular files and reports byte-identical groups using SHA-256. It has no deletion option by design.

### Exit Codes

| Code | Meaning |
| --- | --- |
| `0` | Completed without reported per-file errors |
| `1` | User cancelled or one or more files failed/conflicted |
| `2` | Invalid source/destination or CLI usage |

## Dry Run

Dry-run is the default. It performs classification and reports the intended destination paths, but does not create, rename, move, or delete photo files. Existing identical destinations are reported as `already_present`; different content at the same path is reported as `conflict`.

Use `--apply` only after reviewing the plan. Interactive confirmation is required unless `--yes` is supplied.

## Safety

- Source files are only read. The sorter copies; it does not move or delete photos.
- No operation overwrites an existing destination. Identical content is treated as already present; different content is a conflict.
- Copies are staged in a temporary file in the destination directory and published without replacing an existing path. Temporary files are cleaned up after ordinary failures.
- Symbolic-link files and symbolic-link directories are excluded from scans. A symbolic-link source directory is rejected.
- The destination cannot equal the source or be nested beneath it.
- Category names are validated and resolved destinations are checked to remain inside the output directory.
- Duplicate detection is report-only. Permanent duplicate deletion is intentionally not implemented.
- File metadata is preserved where supported by the host filesystem. Logs contain paths and error messages, not image contents or EXIF values.
- Keep a separate backup. Power loss, hardware failure, filesystem bugs, and external modifications cannot be fully rolled back by an application-level copy routine.

## Examples

Synthetic input:

```text
photos/
├── trip/
│   ├── lake.jpg
│   └── receipt.png
└── pets/
    └── cat.jpg
```

After a successful apply (illustrative categories):

```text
sorted/
├── landscapes/
│   └── lake.jpg
├── docs/
│   └── receipt.png
└── animals/
    └── cat.jpg
```

The original `photos/` tree remains unchanged. If `sorted/landscapes/lake.jpg` already exists with different bytes, that item is skipped as a conflict; it is never overwritten.

## Testing

Install development dependencies and run the checks:

```bash
python -m pip install -e ".[test]"
python -m compileall -q src tests main.py
ruff check .
pytest
pip-audit
```

Tests use synthetic images and temporary directories. They do not read personal photo libraries or use external image services.

## Limitations

- Prompt-based classification can be wrong, especially for ambiguous or mixed-content images.
- Model weights may be downloaded on first use; inference itself is local.
- HEIC/HEIF decoding depends on platform wheels and codec support.
- Exact duplicate detection finds byte-identical files only, not visually similar images.
- Unreadable files are skipped and reported. Insufficient disk space and filesystem permission errors can interrupt an individual copy; other planned files continue.
- The application does not extract EXIF dates, normalize timezones, or classify by capture date.
- Hard-link publication requires filesystem support for hard links. Unsupported filesystems may report a copy error rather than falling back to an overwrite-prone operation.
- Atomicity and metadata preservation depend on filesystem and operating-system behavior.

## License

MIT. See [LICENSE](LICENSE).
