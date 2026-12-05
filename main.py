"""Compatibility entry point; use the installed local-photo-sorter command."""

from local_photo_sorter.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
