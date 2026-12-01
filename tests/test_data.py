"""Tests for image2fen.data: pytest and Pillow only (the torch worker info is faked)."""
import sys
from types import SimpleNamespace

import pytest

pytest.importorskip("PIL")
from PIL import Image  # noqa: E402

from image2fen.data import FenSFTDataset  # noqa: E402


@pytest.fixture
def draw(tmp_path, monkeypatch):
    path = tmp_path / "board.png"
    Image.new("RGB", (8, 8)).save(path)

    def _draw(worker_seed):
        """First random numbers of a fresh dataset copy in a worker (None = main process)."""
        info = None if worker_seed is None else SimpleNamespace(seed=worker_seed)
        monkeypatch.setitem(sys.modules, "torch.utils.data", SimpleNamespace(get_worker_info=lambda: info))
        ds = FenSFTDataset([{"image": str(path), "fen": "8/8/8/8/8/8/8/8"}])
        ds.load_image(0)
        first = ds.rng.random()
        ds.load_image(0)  # must not reseed
        return first, ds.rng.random()

    return _draw


def test_workers_draw_different_augmentations(draw):
    assert len({draw(None), draw(100), draw(101)}) == 3


def test_worker_seed_is_reproducible_and_set_once(draw):
    assert draw(100) == draw(100)
    first, second = draw(100)
    assert first != second
