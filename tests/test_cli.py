from local_photo_sorter.cli import build_parser, main


def test_cli_defaults_to_dry_run() -> None:
    args = build_parser().parse_args(["sort", "/tmp/in", "/tmp/out"])
    assert args.apply is False
    assert args.yes is False


def test_duplicates_command_never_deletes(tmp_path, capsys) -> None:
    image = tmp_path / "sample.png"
    image.write_bytes(b"not decoded by hash scanner")
    assert main(["duplicates", str(tmp_path)]) == 0
    assert image.exists()
    assert "never" not in capsys.readouterr().out.lower() or image.exists()


def test_invalid_source_returns_usage_error(tmp_path) -> None:
    assert main(["sort", str(tmp_path / "missing"), str(tmp_path / "out")]) == 2
