"""Safe filesystem operations and deterministic duplicate helpers."""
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
    source: Path
    destination: Path
    status: str
    detail: str = ""


@dataclass(frozen=True)
class DuplicateGroup:
    digest: str
    paths: tuple[Path, ...]


def normalize_path(value: str | Path) -> Path:
    """Strip surrounding whitespace/quotes, expand home, and resolve."""
    raw = str(value).strip()
    while len(raw) >= 2 and raw[0] == raw[-1] and raw[0] in {"'", '"'}:
        raw = raw[1:-1].strip()
    if not raw:
        raise ValueError("Path must not be empty")
    return Path(raw).expanduser().resolve(strict=False)


def validate_directories(source: str | Path, destination: str | Path) -> tuple[Path, Path]:
    """Resolve and validate two directories, rejecting equal or nested paths."""
    source_path = normalize_path(source)
    destination_path = normalize_path(destination)
    if not source_path.exists() or not source_path.is_dir():
        raise ValueError(f"Input directory does not exist or is not a directory: {source_path}")
    if source_path == destination_path:
        raise ValueError("Input and output directories must be different")
    if source_path in destination_path.parents:
        raise ValueError("Output directory must not be inside input directory")
    if destination_path in source_path.parents:
        raise ValueError("Input directory must not be inside output directory")
    if destination_path.exists() and not destination_path.is_dir():
        raise ValueError(f"Output path exists and is not a directory: {destination_path}")
    return source_path, destination_path


def validate_single_directory(value: str | Path, label: str = "Input") -> Path:
    path = normalize_path(value)
    if not path.exists() or not path.is_dir():
        raise ValueError(f"{label} directory does not exist or is not a directory: {path}")
    return path


def iter_image_files(root: Path, extensions: set[str],
                     on_error: Callable[[OSError], None] | None = None,
                     exclude: Path | None = None) -> Iterable[Path]:
    """Yield supported regular files without following symlinks or output subtree."""
    excluded = exclude.resolve(strict=False) if exclude is not None else None
    for current, directories, filenames in os.walk(root, followlinks=False, onerror=on_error):
        current_path = Path(current).resolve(strict=False)
        if excluded is not None and (current_path == excluded or excluded in current_path.parents):
            directories[:] = []
            continue
        directories[:] = sorted(
            name for name in directories if not (Path(current) / name).is_symlink()
        )
        for filename in sorted(filenames):
            path = Path(current) / filename
            try:
                if path.is_file() and not path.is_symlink() and path.suffix.lower() in extensions:
                    yield path
            except OSError as error:
                if on_error is not None:
                    on_error(error)


def _open_regular_file(path: Path) -> BinaryIO:
    flags = os.O_RDONLY | getattr(os, "O_BINARY", 0) | getattr(os, "O_NOFOLLOW", 0)
    descriptor = os.open(path, flags)
    try:
        if not stat.S_ISREG(os.fstat(descriptor).st_mode):
            raise OSError(f"Not a regular file: {path}")
        return os.fdopen(descriptor, "rb")
    except OSError:
        os.close(descriptor)
        raise


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    """Hash a regular file in bounded chunks."""
    digest = hashlib.sha256()
    with _open_regular_file(path) as stream:
        while chunk := stream.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def keeper_key(path: Path) -> tuple[int, int, str]:
    """Prefer older mtime, then shorter path, then lexical path."""
    return path.stat().st_mtime_ns, len(str(path)), str(path)


def choose_keeper(paths: Iterable[Path]) -> Path:
    candidates = list(paths)
    if not candidates:
        raise ValueError("Cannot choose a keeper from an empty collection")
    return min(candidates, key=keeper_key)


def find_exact_duplicates(
    files: Iterable[Path],
) -> tuple[list[DuplicateGroup], list[tuple[Path, str]]]:
    """Group byte-identical non-empty files and return read errors separately."""
    by_digest: dict[str, list[Path]] = {}
    errors: list[tuple[Path, str]] = []
    for path in files:
        try:
            if path.stat().st_size == 0:
                continue
            by_digest.setdefault(sha256_file(path), []).append(path)
        except OSError as error:
            errors.append((path, str(error)))
    groups = [
        DuplicateGroup(digest, tuple(sorted(paths, key=keeper_key)))
        for digest, paths in sorted(by_digest.items()) if len(paths) > 1
    ]
    return groups, errors


def _same_content(source: Path, destination: Path) -> bool:
    try:
        return (
            source.stat().st_size == destination.stat().st_size
            and sha256_file(source) == sha256_file(destination)
        )
    except OSError:
        return False


def choose_destination(source: Path, root: Path, category: str) -> tuple[Path, str]:
    """Choose a collision-safe destination without following output symlinks."""
    if not category or Path(category).name != category or category in {".", ".."}:
        raise ValueError(f"Invalid category name: {category!r}")
    resolved_root = root.resolve(strict=False)
    category_root = resolved_root / category
    if category_root.is_symlink():
        raise ValueError(f"Category destination must not be a symbolic link: {category_root}")
    if category_root.exists() and not category_root.is_dir():
        raise ValueError(f"Category destination is not a directory: {category_root}")
    candidate = category_root / source.name
    if resolved_root not in candidate.parents:
        raise ValueError("Resolved destination escapes the output directory")
    if not candidate.exists() and not candidate.is_symlink():
        return candidate, "new"
    if not candidate.is_symlink():
        try:
            src_info, dst_info = source.stat(), candidate.stat()
            if (
                src_info.st_size == dst_info.st_size
                and src_info.st_mtime_ns == dst_info.st_mtime_ns
            ):
                return candidate, "already_present"
        except OSError:
            pass
        if candidate.is_file() and _same_content(source, candidate):
            return candidate, "already_present"
    digest = sha256_file(source)[:12]
    suffix_path = candidate.with_name(f"{candidate.stem}_{digest}{candidate.suffix}")
    if not suffix_path.exists() and not suffix_path.is_symlink():
        return suffix_path, "new"
    if (
        suffix_path.is_file()
        and not suffix_path.is_symlink()
        and _same_content(source, suffix_path)
    ):
        return suffix_path, "already_present"
    path_hash = hashlib.sha256(str(source.resolve()).encode("utf-8")).hexdigest()[:8]
    final_path = candidate.with_name(f"{candidate.stem}_{digest}_{path_hash}{candidate.suffix}")
    if final_path.exists() or final_path.is_symlink():
        if (
            final_path.is_file()
            and not final_path.is_symlink()
            and _same_content(source, final_path)
        ):
            return final_path, "already_present"
        raise FileExistsError(f"Destination collision could not be resolved safely: {final_path}")
    return final_path, "new"


def copy_without_overwrite(source: Path, destination: Path) -> CopyResult:
    """Copy with metadata through a temporary file; never overwrite a destination."""
    if source.is_symlink() or not source.is_file():
        return CopyResult(source, destination, "failed", "source is not a regular file")
    if destination.exists() or destination.is_symlink():
        if destination.is_symlink():
            return CopyResult(source, destination, "failed", "destination is a symbolic link")
        if _same_content(source, destination):
            return CopyResult(source, destination, "ok")
        return CopyResult(source, destination, "failed", "destination already exists")
    temporary_name: str | None = None
    try:
        destination.parent.mkdir(parents=True, exist_ok=True)
        descriptor, temporary_name = tempfile.mkstemp(
            prefix=".photo-sorter-", suffix=".tmp", dir=destination.parent
        )
        os.close(descriptor)
        shutil.copy2(source, temporary_name)
        try:
            os.link(temporary_name, destination)
        except FileExistsError:
            if _same_content(source, destination):
                return CopyResult(source, destination, "ok")
            return CopyResult(source, destination, "failed", "destination appeared during copy")
        return CopyResult(source, destination, "ok")
    except OSError as error:
        return CopyResult(source, destination, "failed", str(error))
    finally:
        if temporary_name is not None:
            try:
                os.unlink(temporary_name)
            except FileNotFoundError:
                pass
            except OSError:
                pass
