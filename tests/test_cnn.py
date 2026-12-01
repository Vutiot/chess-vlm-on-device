"""Tests for the CNN baseline (skipped without torch, so in the CI too). No trained model."""
import random

import pytest

pytest.importorskip("PIL")
from PIL import Image  # noqa: E402

from image2fen.data import augment  # noqa: E402

BOARD = "r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R"


def test_augment_without_border_keeps_the_board_edge_to_edge():
    """A white board stays white at its edges. With borders, some seeds change them."""
    def corner_changes(border):
        changed = 0
        for seed in range(40):
            out = augment(Image.new("RGB", (200, 200), "white"), random.Random(seed), border)
            changed += max(out.getpixel((0, 0))) - min(out.getpixel((0, 0))) > 40
        return changed

    assert corner_changes(False) == 0
    assert corner_changes(True) > 0


@pytest.fixture
def cnn():
    pytest.importorskip("torch")
    from image2fen import cnn

    return cnn


def test_squares_are_in_fen_order(cnn):
    img = Image.new("RGB", (256, 256))
    for r in range(8):
        for f in range(8):
            img.paste((r * 30, f * 30, 0), (f * 32, r * 32, f * 32 + 32, r * 32 + 32))
    squares = cnn.to_squares(img)
    assert squares.shape == (64, 3, 32, 32)
    for r in range(8):
        for f in range(8):
            square = (squares[8 * r + f] + 1) * 127.5
            assert square[0].mean().item() == pytest.approx(r * 30, abs=0.01)
            assert square[1].mean().item() == pytest.approx(f * 30, abs=0.01)


def test_labels_round_trip(cnn):
    assert cnn.to_board(cnn.to_labels(BOARD)) == BOARD


def test_untrained_model_gives_a_readable_board(cnn):
    model = cnn.SquareCNN(width=4).eval()
    board = cnn.predict_board(model, Image.new("RGB", (400, 400), "white"))
    assert cnn.board_to_grid(board) is not None


def test_default_size_matches_the_docstring(cnn):
    assert 280_000 < sum(p.numel() for p in cnn.SquareCNN().parameters()) < 300_000
