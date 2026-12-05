"""JSONL resume manifest operations independent of the ML runtime."""
from __future__ import annotations

import json
import os
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path


@dataclass(frozen=True)
class ManifestEntry:
    src: str
    size: int
    mtime_ns: int
    category: str
    dest: str
    status: str
    error: str = ""


def manifest_path(output: Path) -> Path:
    return output / ".sorter_manifest.jsonl"


def read_manifest(
    path: Path, on_error: Callable[[str], None] | None = None
) -> list[ManifestEntry]:
    entries: list[ManifestEntry] = []
    if not path.exists():
        return entries
    with path.open("r", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            try:
                entry = ManifestEntry(**json.loads(line))
                if entry.status not in {"ok", "failed"}:
                    raise ValueError("invalid status")
                entries.append(entry)
            except (json.JSONDecodeError, TypeError, ValueError) as error:
                if on_error is not None:
                    on_error(f"manifest line {line_number}: {error}")
    return entries


def append_manifest(path: Path, entries: list[ManifestEntry]) -> None:
    if not entries:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8", newline="\n") as stream:
        for entry in entries:
            stream.write(json.dumps(asdict(entry), ensure_ascii=False) + "\n")
        stream.flush()
        os.fsync(stream.fileno())


def latest_entries(entries: list[ManifestEntry]) -> dict[str, ManifestEntry]:
    latest: dict[str, ManifestEntry] = {}
    for entry in entries:
        latest[entry.src] = entry
    return latest


def is_processed(entry: ManifestEntry | None, source: Path) -> bool:
    if entry is None or entry.status != "ok":
        return False
    try:
        info = source.stat()
        destination = Path(entry.dest)
        return (
            entry.src == str(source.resolve())
            and entry.size == info.st_size
            and entry.mtime_ns == info.st_mtime_ns
            and not destination.is_symlink()
            and destination.is_file()
        )
    except OSError:
        return False
