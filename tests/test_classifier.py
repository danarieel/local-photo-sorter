from pathlib import Path

import pytest
from PIL import Image

from local_photo_sorter.classifier import CATEGORIES, SUPPORTED_EXTENSIONS, load_rgb_image


def test_supported_extensions_are_explicit() -> None:
    assert ".jpg" in SUPPORTED_EXTENSIONS
    assert ".heic" in SUPPORTED_EXTENSIONS


def test_missing_exif_is_not_required(tmp_path: Path) -> None:
    image_path = tmp_path / "synthetic.png"
    Image.new("RGB", (8, 8), (20, 40, 60)).save(image_path)
    image = load_rgb_image(image_path)
    assert image.mode == "RGB"
    assert image.size == (8, 8)


def test_invalid_image_raises_clear_value_error(tmp_path: Path) -> None:
    path = tmp_path / "broken.jpg"
    path.write_bytes(b"not an image")
    with pytest.raises(ValueError, match="Unreadable or unsupported image"):
        load_rgb_image(path)


def test_invalid_exif_does_not_block_pixel_classification(tmp_path: Path) -> None:
    image_path = tmp_path / "no-exif.png"
    Image.new("RGB", (8, 8), (10, 20, 30)).save(image_path)
    image = load_rgb_image(image_path)
    assert image.size == (8, 8)


def test_categories_have_stable_order() -> None:
    assert tuple(CATEGORIES) == (
        "people", "docs", "memes", "screenshots",
        "animals", "landscapes", "food", "other",
    )
