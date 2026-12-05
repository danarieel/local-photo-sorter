"""Local CLIP image classification with explicit image validation."""

from __future__ import annotations

import math
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pillow_heif
from PIL import Image, UnidentifiedImageError

pillow_heif.register_heif_opener()

SUPPORTED_EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".webp", ".bmp", ".gif", ".heic", ".heif"
}

CATEGORIES: dict[str, tuple[str, ...]] = {
    "people": (
        "a photo of a person", "a selfie", "a portrait of a human", "a group of people"
    ),
    "docs": (
        "a photo of a document", "a scanned document",
        "a photo of a receipt", "handwritten notes"
    ),
    "memes": (
        "an internet meme", "a funny image with text", "a humorous image macro"
    ),
    "screenshots": (
        "a screenshot of a mobile app",
        "a screenshot of a computer desktop",
        "a screenshot of a website",
    ),
    "animals": (
        "a photo of a cat", "a photo of a dog",
        "a photo of an animal", "wildlife photography"
    ),
    "landscapes": (
        "a landscape photo", "a photo of nature",
        "a photo of mountains", "a sunset or sunrise photo"
    ),
    "food": (
        "a photo of food", "a photo of a meal", "a photo of a drink", "food photography"
    ),
    "other": (
        "an abstract image", "a random object",
        "a photo of a building", "a miscellaneous photo"
    ),
}


def load_rgb_image(path: Path) -> Image.Image:
    """Load and fully decode the first frame of an image, returning an independent RGB image."""
    try:
        with Image.open(path) as image:
            image.seek(0)
            image.load()
            return image.convert("RGB")
    except (
        OSError,
        ValueError,
        UnidentifiedImageError,
        Image.DecompressionBombError,
    ) as error:
        raise ValueError(f"Unreadable or unsupported image: {path}: {error}") from error


def select_category(scores: Sequence[float]) -> str:
    """Select the highest-scoring category, keeping the first category on ties."""
    if len(scores) != len(CATEGORIES):
        raise ValueError(f"Expected {len(CATEGORIES)} category scores, received {len(scores)}")
    if not all(math.isfinite(score) for score in scores):
        raise ValueError("Category scores must be finite numbers")
    best_index = max(range(len(scores)), key=scores.__getitem__)
    return tuple(CATEGORIES)[best_index]


class ClipClassifier:
    """Lazy-loaded OpenCLIP classifier; photo bytes remain on the local machine."""

    def __init__(self, model_name: str = "ViT-B-32", device: str = "auto") -> None:
        self.model_name = model_name
        self.device_preference = device
        self._model: Any = None
        self._preprocess: Any = None
        self._tokenizer: Any = None
        self._category_features: Any = None
        self._device: str | None = None

    def _load(self) -> None:
        if self._model is not None:
            return
        try:
            import open_clip
            import torch
        except ImportError as error:
            raise RuntimeError(
                "AI dependencies are missing. Install with: pip install '.[ai]'"
            ) from error

        if self.device_preference == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is not available")
        self._device = (
            "cuda" if self.device_preference == "auto" and torch.cuda.is_available()
            else "cpu" if self.device_preference == "auto"
            else self.device_preference
        )
        model, _, preprocess = open_clip.create_model_and_transforms(
            self.model_name, pretrained="openai"
        )
        self._model = model.to(self._device).eval()
        self._preprocess = preprocess
        self._tokenizer = open_clip.get_tokenizer(self.model_name)
        prompts = [prompt for values in CATEGORIES.values() for prompt in values]
        tokens = self._tokenizer(prompts).to(self._device)
        with torch.no_grad():
            encoded = self._model.encode_text(tokens)
            encoded = encoded / encoded.norm(dim=-1, keepdim=True)
            features = []
            offset = 0
            for prompts_for_category in CATEGORIES.values():
                count = len(prompts_for_category)
                category = encoded[offset:offset + count].mean(dim=0)
                features.append(category / category.norm())
                offset += count
            self._category_features = torch.stack(features)

    def classify(self, path: Path) -> str:
        """Classify one image; malformed files raise ValueError for per-file reporting."""
        self._load()
        image = load_rgb_image(path)
        tensor = self._preprocess(image).unsqueeze(0).to(self._device)
        import torch

        with torch.no_grad():
            features = self._model.encode_image(tensor)
            features = features / features.norm(dim=-1, keepdim=True)
            similarities = features @ self._category_features.T
        return select_category(similarities[0].tolist())
