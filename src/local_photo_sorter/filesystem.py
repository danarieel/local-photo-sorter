"""Safe, non-destructive filesystem operations."""

from __future__ import annotations

import hashlib
import os
import shutil
import stat
import tempfile
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO


@dataclass(frozen=True)
class CopyResult:
    """Outcome of a single copy operation."""

    source: Path
    destination: Path
    status: str
    detail: str = ""


@dataclass(frozen=True)
class DuplicateGroup:
    """Files with identical content hashes."""

    digest: str
    paths: tuple[Path, ...]


def _open_regular_file(path: Path) -> BinaryIO:
    """Open a regular file without following symlinks where the OS supports it."""
    flags = os.O_RDONLY | getattr(os, "O_BINARY", 0) | getattr(os, "O_NOFOLLOW", 0)
    descriptor = os.open(path, flags)
    try:
        if not stat.S_ISREG(os.fstat(descriptor).st_mode):
            raise OSError(f"Not a regular file: {path}")
        return os.fdopen(descriptor, "rb")
    except Exception:
        os.close(descriptor)
        raise


def validate_directories(source: Path, destination: Path) -> tuple[Path, Path]:
    """Validate and normalize source and destination directories."""
    source = source.expanduser()
    if source.is_symlink():
        raise ValueError("A symbolic link cannot be used as the source directory")
    source = source.resolve(strict=True)
    if not source.is_dir():
        raise ValueError(f"Source is not a directory: {source}")

    destination = destination.expanduser()
    if destination.is_symlink():
        raise ValueError("A symbolic link cannot be used as the destination directory")
    destination = destination.resolve(strict=False)
    if destination == source or source in destination.parents:
        raise ValueError("Destination must not be the source directory or inside it")
    if destination.exists() and not destination.is_dir():
        raise ValueError(f"Destination is not a directory: {destination}")
    return source, destination


def iter_image_files(
    root: Path,
    extensions: set[str],
    on_error: Callable[[OSError], None] | None = None,
) -> Iterable[Path]:
    """Yield supported regular files without following symbolic links."""
    for current, directories, filenames in os.walk(
        root, followlinks=False, onerror=on_error
    ):
        current_path = Path(current)
        directories[:] = sorted(
            name for name in directories
            if not (current_path / name).is_symlink()
        )
        for filename in sorted(filenames):
            path = current_path / filename
            try:
                mode = path.lstat().st_mode
            except OSError as error:
                if on_error is not None:
                    on_error(error)
                continue
            if stat.S_ISREG(mode) and path.suffix.lower() in extensions:
                yield path


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    """Return a streaming SHA-256 digest for a regular, non-symlink file."""
    digest = hashlib.sha256()
    with _open_regular_file(path) as stream:
        while chunk := stream.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def find_exact_duplicates(
    files: Iterable[Path],
) -> tuple[list[DuplicateGroup], list[tuple[Path, str]]]:
    """Find byte-identical files and return per-file read errors separately."""
    by_digest: dict[str, list[Path]] = {}
    errors: list[tuple[Path, str]] = []
    for path in files:
        try:
            digest = sha256_file(path)
        except OSError as error:
            errors.append((path, str(error)))
            continue
        by_digest.setdefault(digest, []).append(path)
    groups = [
        DuplicateGroup(digest, tuple(paths))
        for digest, paths in sorted(by_digest.items())
        if len(paths) > 1
    ]
    return groups, errors


def _same_content(source: Path, destination: Path) -> bool:
    try:
        return source.stat().st_size == destination.stat().st_size and (
            sha256_file(source) == sha256_file(destination)
        )
    except OSError:
        return False


def copy_without_overwrite(source: Path, destination: Path) -> CopyResult:
    """Copy one file atomically where possible, never replacing an existing path."""
    if source.is_symlink() or not source.is_file():
        return CopyResult(source, destination, "skipped", "source is not a regular file")
    if destination.exists() or destination.is_symlink():
        if destination.is_symlink():
            return CopyResult(source, destination, "conflict", "destination is a symbolic link")
        if _same_content(source, destination):
            return CopyResult(source, destination, "already_present")
        return CopyResult(source, destination, "conflict", "destination already exists")

    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary_name: str | None = None
    try:
        with _open_regular_file(source) as source_stream:
            descriptor, temporary_name = tempfile.mkstemp(
                prefix=".photo-sorter-", suffix=".tmp", dir=destination.parent
            )
            with os.fdopen(descriptor, "wb") as target_stream:
                shutil.copyfileobj(source_stream, target_stream)
                target_stream.flush()
                os.fsync(target_stream.fileno())
        shutil.copystat(source, temporary_name, follow_symlinks=False)
        try:
            os.link(temporary_name, destination)
        except FileExistsError:
            if _same_content(source, destination):
                return CopyResult(source, destination, "already_present")
            return CopyResult(source, destination, "conflict", "destination appeared during copy")
        return CopyResult(source, destination, "copied")
    except OSError as error:
        return CopyResult(source, destination, "error", str(error))
    finally:
        if temporary_name is not None:
            try:
                os.unlink(temporary_name)
            except FileNotFoundError:
                pass
            except OSError:
                pass


def plan_destination(source: Path, root: Path, category: str) -> Path:
    """Build a contained destination path using the original filename."""
    if not category or Path(category).name != category or category in {".", ".."}:
        raise ValueError(f"Invalid category name: {category!r}")
    destination = (root / category / source.name).resolve(strict=False)
    resolved_root = root.resolve(strict=False)
    if destination != resolved_root and resolved_root not in destination.parents:
        raise ValueError("Resolved destination escapes the output directory")
    return destination


def apply_copy_plan(
    plan: Iterable[tuple[Path, Path]], dry_run: bool = True
) -> list[CopyResult]:
    """Execute a copy plan or report it without writing when dry_run is true."""
    results: list[CopyResult] = []
    for source, destination in plan:
        if dry_run:
            if destination.is_symlink():
                status = "conflict"
            elif not destination.exists():
                status = "would_copy"
            elif _same_content(source, destination):
                status = "already_present"
            else:
                status = "conflict"
            results.append(CopyResult(source, destination, status))
        else:
            results.append(copy_without_overwrite(source, destination))
    return results
