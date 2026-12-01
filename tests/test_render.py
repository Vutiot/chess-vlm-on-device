"""Tests for image2fen.render (Pillow only; the font test is skipped without DejaVu Sans)."""
import random

import pytest

pytest.importorskip("PIL")
from PIL import Image  # noqa: E402

from image2fen import render  # noqa: E402
from image2fen.validate import validate  # noqa: E402


def test_hand_written_positions_are_possible():
    assert all(validate(p).valid for p in render.POSITIONS)


def test_random_positions_are_varied_possible_and_reproducible():
    boards = [render.random_position(random.Random(s)) for s in range(30)]
    assert boards == [render.random_position(random.Random(s)) for s in range(30)]
    assert len(set(boards)) > 20
    assert all(validate(b).valid for b in boards)


def test_perspective_sends_the_corners_to_the_right_place():
    src = [(0, 0), (100, 0), (100, 100), (0, 100)]
    dst = [(12, 9), (110, 15), (105, 118), (8, 108)]
    a, b, c, d, e, f, g, h = render.perspective_coefficients(dst, src)
    for (x, y), (u, v) in zip(dst, src):
        k = g * x + h * y + 1
        assert ((a * x + b * y + c) / k, (d * x + e * y + f) / k) == pytest.approx((u, v), abs=1e-6)


@pytest.mark.parametrize("seed", range(20))
def test_the_whole_board_stays_visible_and_upright(seed):
    _, settings = render.distort(Image.new("RGB", (64, 64)), random.Random(seed))
    corners = settings["corners"]
    assert all(0 <= v <= 1 for corner in corners for v in corner)
    top_left, top_right, bottom_right, bottom_left = corners
    assert top_left[0] < top_right[0] and bottom_left[0] < bottom_right[0]
    assert top_left[1] < bottom_left[1] and top_right[1] < bottom_right[1]


def test_distort_is_reproducible_and_checks_strength():
    img = Image.new("RGB", (64, 64), "white")
    one, two = (render.distort(img, random.Random(3)) for _ in range(2))
    assert one[0].tobytes() == two[0].tobytes() and one[1] == two[1]
    with pytest.raises(ValueError):
        render.distort(img, random.Random(0), 1.5)


def test_board_layout_with_piece_images(tmp_path):
    with pytest.raises(FileNotFoundError, match="wK.png"):
        render.load_pieces(tmp_path)
    for i, p in enumerate("KQRBNPkqrbnp"):
        name = f"{'w' if p.isupper() else 'b'}{p.upper()}.png"
        Image.new("RGBA", (10, 10), (10 * (i + 1), 0, 0, 255)).save(tmp_path / name)
    img = render.draw_board("k7/8/8/8/8/8/8/7K", "green", square=16, pieces=render.load_pieces(tmp_path))
    assert img.size == (128, 128)
    assert img.getpixel((8, 8)) == (70, 0, 0)       # k in a8, top left
    assert img.getpixel((120, 120)) == (10, 0, 0)   # K in h1, bottom right
    assert img.getpixel((24, 8)) == (0x73, 0x95, 0x52)  # b8 is dark
    assert img.getpixel((8, 120)) == (0x73, 0x95, 0x52)  # a1 is dark


def test_font_pieces_are_drawn_where_the_fen_says():
    try:
        font = render.find_font()
    except FileNotFoundError:
        pytest.skip("DejaVu Sans not installed")
    for style in render.PIECE_STYLES:
        empty = render.draw_board("8/8/8/8/8/8/8/8", "blue", style, 32, font)
        for piece in "KQRBNPkqrbnp":
            img = render.draw_board(f"8/8/8/3{piece}4/8/8/8/8", "blue", style, 32, font)
            box = render.ImageChops.difference(img, empty).getbbox()
            assert box and 96 <= box[0] < box[2] <= 128 and 96 <= box[1] < box[3] <= 128
