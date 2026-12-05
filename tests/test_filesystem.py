from pathlib import Path

import pytest

from local_photo_sorter.filesystem import (
    choose_destination,
    choose_keeper,
    copy_without_overwrite,
    find_exact_duplicates,
    iter_image_files,
    normalize_path,
    validate_directories,
    validate_single_directory,
)


def test_normalize_path_expands_home_and_quotes(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    assert normalize_path(' "~/folder" ') == (tmp_path / "folder").resolve()


@pytest.mark.parametrize("layout", ["same", "output_inside_input", "input_inside_output"])
def test_validate_rejects_all_nested_path_layouts(tmp_path: Path, layout: str) -> None:
    outer = tmp_path / "outer"
    inner = outer / "inner"
    outer.mkdir()
    inner.mkdir()
    if layout == "same":
        source, output = outer, outer
    elif layout == "output_inside_input":
        source, output = outer, inner
    else:
        source, output = inner, outer
    with pytest.raises(ValueError):
        validate_directories(source, output)


def test_validate_reports_missing_directory(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="does not exist"):
        validate_single_directory(tmp_path / "missing")


def test_choose_destination_adds_content_suffix_and_never_overwrites(tmp_path: Path) -> None:
    root = tmp_path / "out"
    source_a = tmp_path / "a" / "photo.jpg"
    source_b = tmp_path / "b" / "photo.jpg"
    source_a.parent.mkdir()
    source_b.parent.mkdir()
    source_a.write_bytes(b"first")
    source_b.write_bytes(b"second")
    target, state = choose_destination(source_a, root, "people")
    assert state == "new"
    assert copy_without_overwrite(source_a, target).status == "ok"
    collision, state = choose_destination(source_b, root, "people")
    assert state == "new"
    assert collision != target
    assert copy_without_overwrite(source_b, collision).status == "ok"
    assert target.read_bytes() == b"first"


def test_choose_destination_identical_size_and_mtime_is_existing(tmp_path: Path) -> None:
    import os

    source = tmp_path / "source.jpg"
    source.write_bytes(b"same")
    target = tmp_path / "out" / "people" / source.name
    target.parent.mkdir(parents=True)
    target.write_bytes(b"copy")
    os.utime(target, ns=(source.stat().st_atime_ns, source.stat().st_mtime_ns))
    selected, state = choose_destination(source, tmp_path / "out", "people")
    assert selected == target
    assert state == "already_present"


def test_choose_destination_does_not_follow_file_symlink(tmp_path: Path) -> None:
    source = tmp_path / "source.jpg"
    source.write_bytes(b"source")
    outside = tmp_path / "outside.jpg"
    outside.write_bytes(b"outside")
    category = tmp_path / "out" / "people"
    category.mkdir(parents=True)
    try:
        (category / source.name).symlink_to(outside)
    except (OSError, NotImplementedError):
        pytest.skip("symlinks are unavailable")
    selected, state = choose_destination(source, tmp_path / "out", "people")
    assert state == "new"
    assert selected.parent == category
    assert selected.name != source.name
    assert outside.read_bytes() == b"outside"


def test_choose_destination_rejects_symlink_category_directory(tmp_path: Path) -> None:
    source = tmp_path / "source.jpg"
    source.write_bytes(b"source")
    outside = tmp_path / "outside"
    outside.mkdir()
    output = tmp_path / "out"
    output.mkdir()
    try:
        (output / "people").symlink_to(outside, target_is_directory=True)
    except (OSError, NotImplementedError):
        pytest.skip("symlinks are unavailable")
    with pytest.raises(ValueError, match="symbolic link"):
        choose_destination(source, output, "people")


def test_iter_skips_no_extension_and_directory_named_jpg(tmp_path: Path) -> None:
    (tmp_path / "folder.jpg").mkdir()
    (tmp_path / "no-extension").write_bytes(b"x")
    (tmp_path / "yes.jpg").write_bytes(b"x")
    assert list(iter_image_files(tmp_path, {".jpg"})) == [tmp_path / "yes.jpg"]


def test_iter_skips_symlink_files_and_directories(tmp_path: Path) -> None:
    root = tmp_path / "root"
    root.mkdir()
    real = root / "real.jpg"
    real.write_bytes(b"data")
    target_dir = root / "nested"
    target_dir.mkdir()
    (target_dir / "inside.jpg").write_bytes(b"data")
    try:
        (root / "alias.jpg").symlink_to(real)
        (root / "linked-dir").symlink_to(target_dir, target_is_directory=True)
    except (OSError, NotImplementedError):
        pytest.skip("symlinks are unavailable")
    assert list(iter_image_files(root, {".jpg"})) == [real, target_dir / "inside.jpg"]


def test_duplicate_keeper_is_deterministic_and_empty_files_ignored(tmp_path: Path) -> None:
    import os

    a = tmp_path / "a-long-name.jpg"
    b = tmp_path / "b.jpg"
    c = tmp_path / "empty.jpg"
    a.write_bytes(b"same")
    b.write_bytes(b"same")
    c.write_bytes(b"")
    os.utime(a, ns=(10, 10))
    os.utime(b, ns=(10, 10))
    assert choose_keeper([a, b]) == b
    groups, errors = find_exact_duplicates([a, b, c])
    assert len(groups) == 1
    assert groups[0].paths[0] == b
    assert errors == []


def test_unreadable_duplicate_path_is_reported(tmp_path: Path) -> None:
    groups, errors = find_exact_duplicates([tmp_path / "missing.jpg"])
    assert groups == []
    assert errors


def test_copy_errors_are_reported_not_silenced(tmp_path: Path, monkeypatch) -> None:
    from local_photo_sorter import filesystem

    source = tmp_path / "source.jpg"
    source.write_bytes(b"x")
    destination = tmp_path / "out" / "source.jpg"

    def fail_copy(_source, _destination):
        raise OSError("simulated disk full")

    monkeypatch.setattr(filesystem.shutil, "copy2", fail_copy)
    result = copy_without_overwrite(source, destination)
    assert result.status == "failed"
    assert "disk full" in result.detail
    assert not destination.exists()


def test_copy_never_overwrites_existing_destination(tmp_path: Path) -> None:
    source = tmp_path / "source.jpg"
    destination = tmp_path / "destination.jpg"
    source.write_bytes(b"new")
    destination.write_bytes(b"old")
    result = copy_without_overwrite(source, destination)
    assert result.status == "failed"
    assert destination.read_bytes() == b"old"
