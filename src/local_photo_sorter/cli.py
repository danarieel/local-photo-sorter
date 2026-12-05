"""CLI for resumable, copy-only local photo organization."""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from .classifier import BATCH_SIZE, SUPPORTED_EXTENSIONS, ClipClassifier
from .filesystem import (
    choose_destination,
    choose_keeper,
    copy_without_overwrite,
    find_exact_duplicates,
    iter_image_files,
    normalize_path,
    validate_directories,
    validate_single_directory,
)
from .manifest import (
    ManifestEntry,
    append_manifest,
    is_processed,
    latest_entries,
    manifest_path,
    read_manifest,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="local-photo-sorter")
    subparsers = parser.add_subparsers(dest="command")
    for command in ("sort", "resume"):
        sub = subparsers.add_parser(command)
        sub.add_argument("--input", required=True, type=normalize_path)
        sub.add_argument("--output", required=True, type=normalize_path)
        sub.add_argument("--model", default="ViT-L-14", choices=("ViT-B-32", "ViT-L-14"))
        sub.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda"))
        mode = sub.add_mutually_exclusive_group()
        mode.add_argument(
            "--apply", action="store_true", help="Write copies and update the manifest"
        )
        mode.add_argument("--dry-run", action="store_true", help="Preview only (the default)")
    dedupe = subparsers.add_parser("dedupe")
    dedupe.add_argument("--input", type=normalize_path)
    dedupe.add_argument("--output", type=normalize_path)
    mode = dedupe.add_mutually_exclusive_group()
    mode.add_argument(
        "--dry-run", action="store_true", help="Show groups without deleting (default)"
    )
    mode.add_argument(
        "--apply", action="store_true",
        help="Request deletion after interactive confirmation",
    )
    return parser


def _error_logger(output: Path) -> tuple[logging.Logger, Path]:
    output.mkdir(parents=True, exist_ok=True)
    path = output / "sorter_errors.log"
    logger = logging.getLogger(f"local_photo_sorter.{path}")
    logger.setLevel(logging.ERROR)
    for old_handler in logger.handlers[:]:
        old_handler.close()
        logger.removeHandler(old_handler)
    handler = logging.FileHandler(path, encoding="utf-8")
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    logger.addHandler(handler)
    logger.propagate = False
    return logger, path


def _run_sort(args: argparse.Namespace) -> int:
    try:
        source, output = validate_directories(args.input, args.output)
        output.mkdir(parents=True, exist_ok=True)
        logger, log_path = _error_logger(output)
    except (OSError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    manifest_file = manifest_path(output)
    manifest_errors: list[str] = []
    entries = read_manifest(manifest_file, manifest_errors.append)
    for error in manifest_errors:
        logger.error("%s", error)
    latest = latest_entries(entries)
    scan_errors: list[str] = []

    def report_scan_error(error: OSError) -> None:
        scan_errors.append(str(error))
        logger.error("scan failed: %s", error)

    files = list(iter_image_files(
        source, SUPPORTED_EXTENSIONS, on_error=report_scan_error, exclude=output
    ))
    pending = [path for path in files if not is_processed(latest.get(str(path.resolve())), path)]
    if not pending:
        failed_records = sum(item.status == "failed" for item in latest.values())
        failed_total = failed_records + len(manifest_errors) + len(scan_errors)
        print(f"No pending files. Failed: {failed_total}")
        print(f"Error log: {log_path}")
        return 1 if failed_total else 0
    classifier = ClipClassifier(args.model, args.device)
    failed = len(manifest_errors) + len(scan_errors)
    processed = 0
    for offset in range(0, len(pending), BATCH_SIZE):
        batch = pending[offset:offset + BATCH_SIZE]
        batch_records: list[ManifestEntry] = []
        try:
            results = classifier.classify_batch(batch)
        except (OSError, RuntimeError, ValueError) as error:
            logger.exception("classification batch failed: %s", error)
            results = [(path, None, str(error)) for path in batch]
        for path, category, classification_error in results:
            try:
                info = path.stat()
                if category is None:
                    raise RuntimeError(classification_error or "classification failed")
                destination, decision = choose_destination(path, output, category)
                if decision == "already_present":
                    status, detail = "ok", ""
                elif args.apply:
                    copied = copy_without_overwrite(path, destination)
                    status, detail = copied.status, copied.detail
                else:
                    status, detail = "planned", ""
                if status == "failed":
                    failed += 1
                    logger.error("file failed: %s: %s", path, detail)
                else:
                    processed += 1
                if args.apply:
                    batch_records.append(ManifestEntry(
                        src=str(path.resolve()), size=info.st_size, mtime_ns=info.st_mtime_ns,
                        category=category, dest=str(destination.resolve(strict=False)),
                        status="ok" if status == "ok" else "failed", error=detail,
                    ))
            except (OSError, RuntimeError, ValueError) as error:
                failed += 1
                logger.exception("file failed: %s: %s", path, error)
                if args.apply:
                    try:
                        info = path.stat()
                        batch_records.append(ManifestEntry(
                            src=str(path.resolve()), size=info.st_size, mtime_ns=info.st_mtime_ns,
                            category=category or "", dest="", status="failed", error=str(error),
                        ))
                    except OSError:
                        logger.exception("could not stat failed source: %s", path)
        if args.apply:
            try:
                append_manifest(manifest_file, batch_records)
            except OSError as error:
                logger.exception("manifest flush failed: %s", error)
                failed += len(batch_records)
    for handler in logger.handlers:
        handler.flush()
    print(f"Processed/planned: {processed} | Failed: {failed} | Total: {len(pending)}")
    print(f"Error log: {log_path}")
    if not args.apply:
        print("Dry run: no files copied and no manifest records written. Use --apply to execute.")
    return 1 if failed else 0


def _run_dedupe(args: argparse.Namespace) -> int:
    selected = args.output or args.input
    if selected is None:
        print("error: provide --output (preferred) or --input", file=sys.stderr)
        return 2
    try:
        root = validate_single_directory(selected, "Dedupe target")
        input_root = validate_single_directory(args.input, "Input") if args.input else None
    except ValueError as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    direct_files = [path for path in root.iterdir() if path.is_file() and not path.is_symlink()]
    category_dirs = [path for path in root.iterdir() if path.is_dir() and not path.is_symlink()]
    if input_root is not None and input_root == root:
        print("WARNING: dedupe target is the original input directory; deletion affects originals.")
    if direct_files or not category_dirs:
        print(
            "WARNING: no category layout detected; deletion may affect files directly "
            "in this folder."
        )
    files = list(iter_image_files(root, SUPPORTED_EXTENSIONS))
    groups, errors = find_exact_duplicates(files)
    reclaimable = 0
    for group in groups:
        for path in group.paths[1:]:
            try:
                reclaimable += path.stat().st_size
            except OSError as error:
                errors.append((path, str(error)))
    print(f"Duplicate groups: {len(groups)} | Potential space savings: {reclaimable} bytes")
    for group in groups:
        keeper = choose_keeper(group.paths)
        print(f"KEEP: {keeper}")
        for path in group.paths:
            if path != keeper:
                print(f"REMOVE: {path}")
    for path, error in errors:
        print(f"ERROR: {path}: {error}", file=sys.stderr)
    if not args.apply:
        print("Dry run: no files were deleted.")
        return 1 if errors else 0
    if not groups:
        print("No duplicate files to remove.")
        return 1 if errors else 0
    try:
        answer = input("Permanently delete the listed duplicates? Type 'yes' to continue: ").strip()
    except (EOFError, KeyboardInterrupt):
        answer = ""
    if answer != "yes":
        print("Cancelled; no files were deleted.")
        return 1 if errors else 0
    removed = 0
    for group in groups:
        keeper = choose_keeper(group.paths)
        for path in group.paths:
            if path == keeper:
                continue
            try:
                path.unlink()
                removed += 1
            except OSError as error:
                print(f"ERROR deleting {path}: {error}", file=sys.stderr)
                errors.append((path, str(error)))
    print(f"Deleted: {removed} | Failed: {len(errors)}")
    return 1 if errors else 0


def interactive_menu() -> int:
    print("1) Sort  2) Find missing / resume  3) Dedupe  0) Exit")
    choice = input("Select: ").strip()
    if choice == "0":
        return 0
    if choice not in {"1", "2", "3"}:
        print("Invalid selection.")
        return 2
    try:
        source = normalize_path(input("Input directory: "))
        if choice == "3":
            target = normalize_path(input("Dedupe target directory: "))
            namespace = argparse.Namespace(
                input=source, output=target, dry_run=True, apply=False
            )
            return _run_dedupe(namespace)
        output = normalize_path(input("Output directory: "))
    except ValueError as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    namespace = argparse.Namespace(
        input=source, output=output, model="ViT-L-14",
        device="auto", apply=False, dry_run=True,
    )
    return _run_sort(namespace)


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command is None:
        return interactive_menu()
    if args.command in {"sort", "resume"}:
        return _run_sort(args)
    if args.command == "dedupe":
        return _run_dedupe(args)
    parser.error("unknown command")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
