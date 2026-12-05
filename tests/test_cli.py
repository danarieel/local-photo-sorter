from pathlib import Path
import shutil

from PIL import Image

from local_photo_sorter import cli
from local_photo_sorter.cli import build_parser, main


def test_cli_exposes_subcommands_and_rejects_dedupe_yes() -> None:
    parser = build_parser()
    assert parser.parse_args(["sort", "--input", "in", "--output", "out"]).command == "sort"
    assert parser.parse_args(["resume", "--input", "in", "--output", "out"]).command == "resume"
    assert parser.parse_args(["dedupe", "--dry-run", "--output", "out"]).dry_run
    try:
        parser.parse_args(["dedupe", "--yes", "--output", "out"])
    except SystemExit as error:
        assert error.code == 2
    else:
        raise AssertionError("--yes must not be accepted for dedupe")


def test_end_to_end_sort_and_resume_are_idempotent(tmp_path: Path, monkeypatch, capsys) -> None:
    source = tmp_path / "фото архив"
    output = tmp_path / "готово"
    source.mkdir()
    for name in ("photo_123.jpg", "second.jpg", "third.jpg", "fourth.jpg"):
        Image.new("RGB", (4, 4), (30, 60, 90)).save(source / name)

    class FakeClassifier:
        def __init__(self, *_args, **_kwargs):
            pass

        def classify_batch(self, paths):
            return [(path, "people", "") for path in paths]

    monkeypatch.setattr(cli, "ClipClassifier", FakeClassifier)
    assert main(["sort", "--input", str(source), "--output", str(output), "--apply"]) == 0
    assert len(list(output.rglob("*.jpg"))) == 4
    first_manifest = (output / ".sorter_manifest.jsonl").read_text(encoding="utf-8")
    assert main(["resume", "--input", str(source), "--output", str(output), "--apply"]) == 0
    assert len(list(output.rglob("*.jpg"))) == 4
    assert (output / ".sorter_manifest.jsonl").read_text(encoding="utf-8") == first_manifest
    assert "No pending files" in capsys.readouterr().out


def test_resume_retries_failed_record(tmp_path: Path, monkeypatch) -> None:
    source = tmp_path / "input"
    output = tmp_path / "output"
    source.mkdir()
    Image.new("RGB", (2, 2)).save(source / "retry.jpg")

    class FakeClassifier:
        calls = 0

        def __init__(self, *_args, **_kwargs):
            pass

        def classify_batch(self, paths):
            type(self).calls += 1
            if type(self).calls == 1:
                return [(path, None, "synthetic transient error") for path in paths]
            return [(path, "people", "") for path in paths]

    monkeypatch.setattr(cli, "ClipClassifier", FakeClassifier)
    assert main(["sort", "--input", str(source), "--output", str(output), "--apply"]) == 1
    assert main(["resume", "--input", str(source), "--output", str(output), "--apply"]) == 0
    assert (output / "people" / "retry.jpg").is_file()


def test_old_output_fallback_adopts_copy_without_copying(tmp_path: Path, monkeypatch) -> None:
    source = tmp_path / "input"
    output = tmp_path / "output"
    source.mkdir()
    original = source / "legacy.jpg"
    Image.new("RGB", (3, 3), (10, 20, 30)).save(original)
    target = output / "people" / original.name
    target.parent.mkdir(parents=True)
    shutil.copy2(original, target)
    before = target.stat().st_ino

    class FakeClassifier:
        def __init__(self, *_args, **_kwargs):
            pass

        def classify_batch(self, paths):
            return [(path, "people", "") for path in paths]

    monkeypatch.setattr(cli, "ClipClassifier", FakeClassifier)
    assert main(["sort", "--input", str(source), "--output", str(output), "--apply"]) == 0
    assert target.stat().st_ino == before
    assert '"status": "ok"' in (output / ".sorter_manifest.jsonl").read_text(encoding="utf-8")


def test_dry_run_does_not_create_copies_or_manifest(tmp_path: Path, monkeypatch) -> None:
    source = tmp_path / "input"
    output = tmp_path / "output"
    source.mkdir()
    Image.new("RGB", (2, 2)).save(source / "one.jpg")

    class FakeClassifier:
        def __init__(self, *_args, **_kwargs):
            pass

        def classify_batch(self, paths):
            return [(path, "people", "") for path in paths]

    monkeypatch.setattr(cli, "ClipClassifier", FakeClassifier)
    assert main(["sort", "--input", str(source), "--output", str(output)]) == 0
    assert not (output / "people" / "one.jpg").exists()
    assert not (output / ".sorter_manifest.jsonl").exists()


def test_empty_input_does_not_load_classifier(tmp_path: Path, monkeypatch) -> None:
    source = tmp_path / "input"
    source.mkdir()
    output = tmp_path / "output"

    class ExplodingClassifier:
        def __init__(self, *_args, **_kwargs):
            raise AssertionError("classifier should not load for empty input")

    monkeypatch.setattr(cli, "ClipClassifier", ExplodingClassifier)
    assert main(["sort", "--input", str(source), "--output", str(output), "--apply"]) == 0


def test_failed_classification_is_logged_and_manifested(tmp_path: Path, monkeypatch) -> None:
    source = tmp_path / "input"
    output = tmp_path / "output"
    source.mkdir()
    Image.new("RGB", (2, 2)).save(source / "broken.jpg")

    class FakeClassifier:
        def __init__(self, *_args, **_kwargs):
            pass

        def classify_batch(self, paths):
            return [(path, None, "synthetic decode failure") for path in paths]

    monkeypatch.setattr(cli, "ClipClassifier", FakeClassifier)
    assert main(["sort", "--input", str(source), "--output", str(output), "--apply"]) == 1
    assert "synthetic decode failure" in (output / "sorter_errors.log").read_text(encoding="utf-8")
    assert '"status": "failed"' in (output / ".sorter_manifest.jsonl").read_text(encoding="utf-8")


def test_dedupe_dry_run_does_not_delete(tmp_path: Path, capsys) -> None:
    root = tmp_path / "sorted"
    root.mkdir()
    first = root / "one.jpg"
    second = root / "two.jpg"
    first.write_bytes(b"same")
    second.write_bytes(b"same")
    assert main(["dedupe", "--output", str(root), "--dry-run"]) == 0
    assert first.exists() and second.exists()
    assert "Dry run" in capsys.readouterr().out
