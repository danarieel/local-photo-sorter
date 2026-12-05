from pathlib import Path

import pytest
from PIL import Image

from local_photo_sorter.classifier import (
    CATEGORIES,
    SUPPORTED_EXTENSIONS,
    load_rgb_image,
    select_category,
)


def test_supported_extensions_are_explicit() -> None:
    assert ".jpg" in SUPPORTED_EXTENSIONS
    assert ".heic" in SUPPORTED_EXTENSIONS


def test_missing_exif_is_not_required(tmp_path: Path) -> None:
    image_path = tmp_path / "synthetic.png"
    Image.new("RGB", (8, 8), (20, 40, 60)).save(image_path)
    image = load_rgb_image(image_path)
    assert image.mode == "RGB"
    assert image.size == (8, 8)


def test_malformed_exif_is_ignored_for_pixel_classification(tmp_path: Path) -> None:
    import struct

    image_path = tmp_path / "malformed-exif.jpg"
    image = Image.new("RGB", (8, 8), (10, 20, 30))
    image.save(image_path, format="JPEG")
    jpeg_data = image_path.read_bytes()
    payload = b"Exif\x00\x00not-a-valid-tiff"
    app1 = b"\xff\xe1" + struct.pack(">H", len(payload) + 2) + payload
    image_path.write_bytes(jpeg_data[:2] + app1 + jpeg_data[2:])
    decoded = load_rgb_image(image_path)
    assert decoded.size == (8, 8)


def test_invalid_image_raises_clear_value_error(tmp_path: Path) -> None:
    path = tmp_path / "broken.jpg"
    path.write_bytes(b"not an image")
    with pytest.raises(ValueError, match="Unreadable or unsupported image"):
        load_rgb_image(path)


def test_category_selection_is_deterministic_and_stable_on_ties() -> None:
    scores = [0.1] * len(CATEGORIES)
    scores[2] = 0.9
    assert select_category(scores) == "memes"
    scores[4] = 0.9
    assert select_category(scores) == "memes"


def test_category_selection_rejects_invalid_scores() -> None:
    with pytest.raises(ValueError, match="finite"):
        select_category([float("nan")] * len(CATEGORIES))


def test_categories_have_stable_order() -> None:
    assert tuple(CATEGORIES) == (
        "people", "docs", "memes", "screenshots",
        "animals", "landscapes", "food", "other",
    )
