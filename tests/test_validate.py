"""Tests for image2fen.validate (standard library and pytest only)."""
import pytest

from image2fen.validate import validate


@pytest.mark.parametrize("text", [
    "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR",
    "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
    "The FEN is 8/8/4k3/8/2K5/8/3P4/8.",
    "k7/8/8/8/8/8/8/KQQQQQQQ",             # 6 extra queens, no pawn
    "k7/8/8/8/8/8/PPPPPPP1/KQQ5",          # 1 extra queen, 7 pawns
    "k7/8/8/8/8/8/PPPPPPPP/KBB5",          # bishops on opposite colours: no promotion needed
])
def test_plausible_boards_are_accepted(text):
    assert validate(text) == (True, "ok")


@pytest.mark.parametrize("text, reason", [
    ("", "malformed"),
    ("8/8/8/8/8/8/8", "malformed"),
    ("8/6r1/8/1R6/8/8/4K3/3r2k", "malformed"),
    ("8/8/4k3/8/8/8/8/8", "white_kings"),
    ("8/8/4k3/8/2K1K3/8/8/8", "white_kings"),
    ("8/8/8/8/2K5/8/8/8", "black_kings"),
    ("P7/8/4k3/8/2K5/8/8/8", "pawn_on_back_rank"),
    ("8/8/4k3/8/2K5/8/8/7p", "pawn_on_back_rank"),
    ("k7/8/8/8/8/Q7/PPPPPPPP/RNBQKBNR", "white_too_many_pieces"),
    ("k7/8/8/8/8/P7/PPPPPPPP/K7", "white_too_many_pawns"),
    ("k7/pppppppp/p7/8/8/8/8/K7", "black_too_many_pawns"),
    ("k7/8/8/8/8/8/PPPPPPPP/KQQ5", "white_impossible_promotions"),
    ("k7/8/8/8/8/8/PPPPPPPP/KB1B4", "white_impossible_promotions"),  # same-coloured bishops
    ("krrr4/pppppppp/8/8/8/8/8/K7", "black_impossible_promotions"),
])
def test_impossible_boards_are_rejected_with_a_reason(text, reason):
    assert validate(text) == (False, reason)
