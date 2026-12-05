"""Command-line interface for safe local photo organization."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .classifier import SUPPORTED_EXTENSIONS, ClipClassifier
from .filesystem import (
    apply_copy_plan,
    find_exact_duplicates,
    iter_image_files,
    plan_destination,
    validate_directories,
)


def build_parser() -> argparse.ArgumentParser:
    """Build the command-line parser."""
    parser = argparse.ArgumentParser(
        prog="local-photo-sorter",
        description="Classify local images and organize copies without overwriting files.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    sort_parser = subparsers.add_parser("sort", help="Classify images and copy them by category")
    sort_parser.add_argument("source", type=Path)
    sort_parser.add_argument("destination", type=Path)
    sort_parser.add_argument("--model", choices=("ViT-B-32", "ViT-L-14"), default="ViT-B-32")
    sort_parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    sort_parser.add_argument("--apply", action="store_true", help="Write files; default is dry-run")
    sort_parser.add_argument("--yes", action="store_true", help="Skip interactive confirmation")
    sort_parser.add_argument("--verbose", action="store_true")

    duplicates_parser = subparsers.add_parser(
        "duplicates", help="Report exact duplicates; this command never deletes files"
    )
    duplicates_parser.add_argument("source", type=Path)
    return parser


def _run_sort(args: argparse.Namespace) -> int:
    try:
        source, destination = validate_directories(args.source, args.destination)
    except (OSError, RuntimeError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2

    scan_errors: list[OSError] = []

    def report_scan_error(error: OSError) -> None:
        scan_errors.append(error)
        print(f"scan error: {error}", file=sys.stderr)

    files = list(iter_image_files(source, SUPPORTED_EXTENSIONS, on_error=report_scan_error))
    if not files:
        print(f"No supported image files found. Scan errors: {len(scan_errors)}")
        return 1 if scan_errors else 0

    classifier = ClipClassifier(args.model, args.device)
    plan: list[tuple[Path, Path]] = []
    errors = len(scan_errors)
    for index, path in enumerate(files):
        try:
            category = classifier.classify(path)
            plan.append((path, plan_destination(path, destination, category)))
        except ValueError as error:
            errors += 1
            print(f"skip: {path}: {error}", file=sys.stderr)
        except (OSError, RuntimeError) as error:
            errors += len(files) - index
            print(f"batch aborted at {path}: {error}", file=sys.stderr)
            break

    print(f"Classified: {len(plan)} | Skipped/errors: {errors}")
    if args.apply and not args.yes and not _confirm():
        print("Cancelled; no files were copied.")
        return 1

    results = apply_copy_plan(plan, dry_run=not args.apply)
    for result in results:
        if not args.apply or args.verbose or result.status in {"conflict", "error", "skipped"}:
            message = (
                f"{result.status}: {result.source} -> "
                f"{result.destination} {result.detail}"
            )
            print(message.rstrip())

    counts: dict[str, int] = {}
    for result in results:
        counts[result.status] = counts.get(result.status, 0) + 1
    print("Summary: " + ", ".join(f"{key}={value}" for key, value in sorted(counts.items())))
    return 1 if errors or any(item.status in {"error", "conflict"} for item in results) else 0


def _run_duplicates(args: argparse.Namespace) -> int:
    source = args.source.expanduser()
    if source.is_symlink() or not source.exists() or not source.is_dir():
        print(f"error: source must be an existing non-symlink directory: {source}", file=sys.stderr)
        return 2

    scan_errors: list[OSError] = []

    def report_scan_error(error: OSError) -> None:
        scan_errors.append(error)
        print(f"scan error: {error}", file=sys.stderr)

    files = list(
        iter_image_files(source.resolve(), SUPPORTED_EXTENSIONS, on_error=report_scan_error)
    )
    groups, errors = find_exact_duplicates(files)
    error_count = len(scan_errors) + len(errors)
    print(
        f"Scanned: {len(files)} | Duplicate groups: {len(groups)} "
        f"| Read errors: {error_count}"
    )
    for group in groups:
        print(f"sha256:{group.digest}")
        for path in group.paths:
            print(f"  {path}")
    for path, error in errors:
        print(f"error: {path}: {error}", file=sys.stderr)
    print("No files were modified. Duplicate removal is intentionally unsupported.")
    return 1 if error_count else 0


def _confirm() -> bool:
    try:
        return input("Copy files to the destination? Type 'yes' to continue: ").strip() == "yes"
    except (EOFError, KeyboardInterrupt):
        return False


def main(argv: list[str] | None = None) -> int:
    """Run the CLI and return a process exit code."""
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "sort":
        return _run_sort(args)
    if args.command == "duplicates":
        return _run_duplicates(args)
    parser.error("unknown command")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
