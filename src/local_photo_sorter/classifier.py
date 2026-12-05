"""Local CLIP classifier with lazy imports and CUDA OOM batch reduction."""
from __future__ import annotations

import math
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pillow_heif
from PIL import Image, UnidentifiedImageError

pillow_heif.register_heif_opener()

SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".gif", ".heic", ".heif"}
BATCH_SIZE = 16
CATEGORIES: dict[str, tuple[str, ...]] = {
    "people": (
        "a photo of a person", "a selfie", "a portrait of a human", "a group of people"
    ),
    "docs": (
        "a photo of a document", "a scanned document",
        "a photo of a receipt", "handwritten notes",
    ),
    "memes": ("an internet meme", "a funny image with text", "a humorous image macro"),
    "screenshots": (
        "a screenshot of a mobile app", "a screenshot of a computer desktop",
        "a screenshot of a website",
    ),
    "animals": (
        "a photo of a cat", "a photo of a dog",
        "a photo of an animal", "wildlife photography",
    ),
    "landscapes": (
        "a landscape photo", "a photo of nature",
        "a photo of mountains", "a sunset or sunrise photo",
    ),
    "food": ("a photo of food", "a photo of a meal", "a photo of a drink", "food photography"),
    "other": (
        "an abstract image", "a random object",
        "a photo of a building", "a miscellaneous photo",
    ),
}


def load_rgb_image(path: Path) -> Image.Image:
    """Decode an image under a context manager and return independent RGB pixels."""
    try:
        with Image.open(path) as image:
            image.seek(0)
            image.load()
            return image.convert("RGB")
    except (OSError, ValueError, UnidentifiedImageError, Image.DecompressionBombError) as error:
        raise ValueError(f"Unreadable or unsupported image: {path}: {error}") from error


def select_category(scores: Sequence[float]) -> str:
    """Select the maximum score, retaining category order for ties."""
    if len(scores) != len(CATEGORIES):
        raise ValueError(f"Expected {len(CATEGORIES)} category scores, received {len(scores)}")
    if not all(math.isfinite(score) for score in scores):
        raise ValueError("Category scores must be finite numbers")
    return tuple(CATEGORIES)[max(range(len(scores)), key=scores.__getitem__)]


class ClipClassifier:
    """Lazy-loaded OpenCLIP model with recursive CUDA OOM batch reduction."""

    def __init__(self, model_name: str = "ViT-L-14", device: str = "auto") -> None:
        self.model_name = model_name
        self.device_preference = device
        self._model: Any = None
        self._preprocess: Any = None
        self._category_features: Any = None
        self._device: str | None = None
        self._torch: Any = None

    def load_model(self) -> None:
        if self._model is not None:
            return
        try:
            import open_clip
            import torch
        except ImportError as error:
            raise RuntimeError("AI dependencies missing; install requirements.txt") from error
        self._torch = torch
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
        tokenizer = open_clip.get_tokenizer(self.model_name)
        prompts = [prompt for values in CATEGORIES.values() for prompt in values]
        with torch.no_grad():
            encoded = self._model.encode_text(tokenizer(prompts).to(self._device))
            encoded = encoded / encoded.norm(dim=-1, keepdim=True)
            features = []
            offset = 0
            for prompts_for_category in CATEGORIES.values():
                count = len(prompts_for_category)
                category = encoded[offset:offset + count].mean(dim=0)
                features.append(category / category.norm())
                offset += count
            self._category_features = torch.stack(features)

    def _infer(self, paths: list[Path]) -> list[tuple[Path, str | None, str]]:
        torch = self._torch
        tensors: list[Any] = []
        valid_paths: list[Path] = []
        results: dict[Path, tuple[Path, str | None, str]] = {}
        for path in paths:
            try:
                image = load_rgb_image(path)
                tensors.append(self._preprocess(image))
                valid_paths.append(path)
            except (OSError, ValueError, RuntimeError) as error:
                results[path] = (path, None, str(error))
        if tensors:
            batch = torch.stack(tensors).to(self._device)
            with torch.no_grad():
                features = self._model.encode_image(batch)
                features = features / features.norm(dim=-1, keepdim=True)
                scores = (features @ self._category_features.T).tolist()
            for path, values in zip(valid_paths, scores, strict=True):
                results[path] = (path, select_category(values), "")
        return [results[path] for path in paths]

    def classify_batch(self, paths: list[Path]) -> list[tuple[Path, str | None, str]]:
        """Classify a batch; on CUDA OOM clear cache and retry with half-sized batches."""
        if not paths:
            return []
        self.load_model()
        try:
            return self._infer(paths)
        except self._torch.cuda.OutOfMemoryError as error:
            if self._device == "cuda":
                self._torch.cuda.empty_cache()
            if len(paths) == 1:
                return [(paths[0], None, f"CUDA out of memory at batch size 1: {error}")]
            midpoint = max(1, len(paths) // 2)
            return self.classify_batch(paths[:midpoint]) + self.classify_batch(paths[midpoint:])

    def classify(self, path: Path) -> str:
        result = self.classify_batch([path])[0]
        if result[1] is None:
            raise ValueError(result[2])
        return result[1]
