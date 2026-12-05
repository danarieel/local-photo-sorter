from pathlib import Path

import pytest

from local_photo_sorter import filesystem
from local_photo_sorter.filesystem import (
    apply_copy_plan,
    copy_without_overwrite,
    find_exact_duplicates,
    iter_image_files,
    plan_destination,
    sha256_file,
    validate_directories,
)


def test_validate_rejects_destination_inside_source(tmp_path: Path) -> None:
    source = tmp_path / "source"
    source.mkdir()
    with pytest.raises(ValueError):
        validate_directories(source, source / "output")


def test_validate_rejects_file_as_source(tmp_path: Path) -> None:
    source = tmp_path / "photo.jpg"
    source.write_bytes(b"synthetic")
    with pytest.raises(ValueError):
        validate_directories(source, tmp_path / "output")


def test_validate_rejects_symlink_source_and_destination(tmp_path: Path) -> None:
    real = tmp_path / "real"
    real.mkdir()
    link = tmp_path / "link"
    output_link = tmp_path / "output-link"
    try:
        link.symlink_to(real, target_is_directory=True)
        output_link.symlink_to(real, target_is_directory=True)
    except (OSError, NotImplementedError):
        pytest.skip("symlinks are unavailable")
    with pytest.raises(ValueError, match="symbolic link"):
        validate_directories(link, tmp_path / "out")
    with pytest.raises(ValueError, match="symbolic link"):
        validate_directories(real, output_link)


def test_duplicate_names_do_not_overwrite(tmp_path: Path) -> None:
    first = tmp_path / "one" / "photo.jpg"
    second = tmp_path / "two" / "photo.jpg"
    first.parent.mkdir()
    second.parent.mkdir()
    first.write_bytes(b"first")
    second.write_bytes(b"second")
    destination = tmp_path / "out" / "people" / "photo.jpg"
    assert copy_without_overwrite(first, destination).status == "copied"
    collision = copy_without_overwrite(second, destination)
    assert collision.status == "conflict"
    assert destination.read_bytes() == b"first"


def test_identical_destination_is_idempotent(tmp_path: Path) -> None:
    source = tmp_path / "source.jpg"
    destination = tmp_path / "destination.jpg"
    source.write_bytes(b"same")
    destination.write_bytes(b"same")
    assert copy_without_overwrite(source, destination).status == "already_present"


def test_dry_run_does_not_create_files(tmp_path: Path) -> None:
    source = tmp_path / "source.jpg"
    destination = tmp_path / "out" / "photo.jpg"
    source.write_bytes(b"fixture")
    result = apply_copy_plan([(source, destination)], dry_run=True)
    assert result[0].status == "would_copy"
    assert not destination.exists()


def test_dry_run_reports_dangling_destination_symlink_as_conflict(tmp_path: Path) -> None:
    source = tmp_path / "source.jpg"
    destination = tmp_path / "out.jpg"
    source.write_bytes(b"fixture")
    try:
        destination.symlink_to(tmp_path / "missing-target")
    except (OSError, NotImplementedError):
        pytest.skip("symlinks are unavailable")
    result = apply_copy_plan([(source, destination)], dry_run=True)
    assert result[0].status == "conflict"


def test_copy_applies_without_overwrite(tmp_path: Path) -> None:
    source = tmp_path / "source.jpg"
    destination = tmp_path / "out" / "photo.jpg"
    source.write_bytes(b"fixture")
    result = copy_without_overwrite(source, destination)
    assert result.status == "copied"
    assert destination.read_bytes() == b"fixture"
    assert source.exists()
    assert copy_without_overwrite(source, destination).status == "already_present"


def test_symlinks_are_not_scanned_or_copied(tmp_path: Path) -> None:
    root = tmp_path / "root"
    root.mkdir()
    real = root / "real.jpg"
    real.write_bytes(b"fixture")
    link = root / "link.jpg"
    try:
        link.symlink_to(real)
    except (OSError, NotImplementedError):
        pytest.skip("symlinks are unavailable")
    assert list(iter_image_files(root, {".jpg"})) == [real]
    assert copy_without_overwrite(link, tmp_path / "out.jpg").status == "skipped"
    if hasattr(__import__("os"), "O_NOFOLLOW"):
        with pytest.raises(OSError):
            sha256_file(link)


def test_destination_category_cannot_escape_root(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        plan_destination(tmp_path / "a.jpg", tmp_path / "out", "../outside")


def test_duplicate_detection_is_read_only(tmp_path: Path) -> None:
    first = tmp_path / "a.jpg"
    second = tmp_path / "b.jpg"
    first.write_bytes(b"identical")
    second.write_bytes(b"identical")
    groups, errors = find_exact_duplicates([first, second])
    assert len(groups) == 1
    assert errors == []
    assert first.read_bytes() == second.read_bytes() == b"identical"


def test_unreadable_file_is_reported(tmp_path: Path) -> None:
    missing = tmp_path / "missing.jpg"
    groups, errors = find_exact_duplicates([missing])
    assert groups == []
    assert errors and errors[0][0] == missing


def test_interrupted_copy_cleans_temporary_file(tmp_path: Path, monkeypatch) -> None:
    source = tmp_path / "source.jpg"
    destination = tmp_path / "out.jpg"
    source.write_bytes(b"synthetic payload")

    def fail_copy(_source, _destination):
        _destination.write(b"partial")
        raise OSError("simulated interruption")

    monkeypatch.setattr(filesystem.shutil, "copyfileobj", fail_copy)
    result = copy_without_overwrite(source, destination)
    assert result.status == "error"
    assert not destination.exists()
    assert list(tmp_path.glob(".photo-sorter-*.tmp")) == []


def test_repeat_plan_does_not_overwrite_existing_photo(tmp_path: Path) -> None:
    source = tmp_path / "source.jpg"
    destination = tmp_path / "out.jpg"
    source.write_bytes(b"original")
    assert copy_without_overwrite(source, destination).status == "copied"
    source.write_bytes(b"changed")
    assert copy_without_overwrite(source, destination).status == "conflict"
    assert destination.read_bytes() == b"original"
