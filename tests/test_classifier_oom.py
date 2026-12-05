from pathlib import Path
from types import SimpleNamespace

from local_photo_sorter.classifier import ClipClassifier


def test_cuda_oom_reduces_batch_and_retries(monkeypatch) -> None:
    class FakeOutOfMemory(RuntimeError):
        pass

    attempts: list[int] = []
    cache_clears: list[bool] = []
    fake_torch = SimpleNamespace(
        cuda=SimpleNamespace(
            OutOfMemoryError=FakeOutOfMemory,
            empty_cache=lambda: cache_clears.append(True),
        )
    )
    classifier = ClipClassifier()
    classifier._torch = fake_torch
    classifier._device = "cuda"
    classifier.load_model = lambda: None

    def fake_infer(paths: list[Path]):
        attempts.append(len(paths))
        if len(paths) > 1:
            raise FakeOutOfMemory("simulated OOM")
        return [(paths[0], "people", "")]

    monkeypatch.setattr(classifier, "_infer", fake_infer)
    paths = [Path(f"photo-{index}.jpg") for index in range(4)]
    results = classifier.classify_batch(paths)
    assert [result[1] for result in results] == ["people"] * 4
    assert attempts == [4, 2, 1, 1, 2, 1, 1]
    assert len(cache_clears) == 3


def test_cuda_oom_at_batch_size_one_marks_file_failed(monkeypatch) -> None:
    class FakeOutOfMemory(RuntimeError):
        pass

    fake_torch = SimpleNamespace(
        cuda=SimpleNamespace(OutOfMemoryError=FakeOutOfMemory, empty_cache=lambda: None)
    )
    classifier = ClipClassifier()
    classifier._torch = fake_torch
    classifier._device = "cuda"
    classifier.load_model = lambda: None

    def fake_infer(paths: list[Path]):
        raise FakeOutOfMemory("single image too large")

    monkeypatch.setattr(classifier, "_infer", fake_infer)
    result = classifier.classify_batch([Path("large.jpg")])
    assert result[0][1] is None
    assert "batch size 1" in result[0][2]
