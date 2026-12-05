from pathlib import Path

from local_photo_sorter.filesystem import normalize_path
from local_photo_sorter.manifest import (
    ManifestEntry,
    append_manifest,
    is_processed,
    latest_entries,
    read_manifest,
)


def make_entry(source: Path, destination: Path, status: str = "ok") -> ManifestEntry:
    info = source.stat()
    return ManifestEntry(str(source.resolve()), info.st_size, info.st_mtime_ns,
                         "people", str(destination), status)


def test_manifest_round_trip_and_processed_check(tmp_path: Path) -> None:
    source = tmp_path / "source.jpg"
    destination = tmp_path / "output.jpg"
    source.write_bytes(b"synthetic")
    destination.write_bytes(b"copy")
    path = tmp_path / ".sorter_manifest.jsonl"
    record = make_entry(source, destination)
    append_manifest(path, [record])
    loaded = read_manifest(path)
    assert loaded == [record]
    assert is_processed(latest_entries(loaded)[str(source.resolve())], source)


def test_manifest_does_not_treat_symlink_destination_as_processed(tmp_path: Path) -> None:
    source = tmp_path / "source.jpg"
    outside = tmp_path / "outside.jpg"
    source.write_bytes(b"source")
    outside.write_bytes(b"outside")
    link = tmp_path / "link.jpg"
    try:
        link.symlink_to(outside)
    except (OSError, NotImplementedError):
        return
    record = make_entry(source, link)
    assert not is_processed(record, source)


def test_failed_manifest_entry_is_not_processed(tmp_path: Path) -> None:
    source = tmp_path / "source.jpg"
    source.write_bytes(b"x")
    record = make_entry(source, tmp_path / "missing", status="failed")
    assert not is_processed(record, source)


def test_corrupt_last_manifest_line_is_ignored(tmp_path: Path) -> None:
    source = tmp_path / "source.jpg"
    destination = tmp_path / "destination.jpg"
    source.write_bytes(b"x")
    destination.write_bytes(b"x")
    path = tmp_path / ".sorter_manifest.jsonl"
    append_manifest(path, [make_entry(source, destination)])
    with path.open("a", encoding="utf-8") as stream:
        stream.write('{"src":')
    errors: list[str] = []
    assert len(read_manifest(path, errors.append)) == 1
    assert errors and "line 2" in errors[0]


def test_normalize_path_quotes_and_relative_path(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    expected = (tmp_path / "folder with spaces").resolve()
    assert normalize_path('  "./folder with spaces"  ') == expected
    assert normalize_path("'./folder'") == (tmp_path / "folder").resolve()
