"""Reject boards that cannot occur in a legal chess game, so that the app can abstain.

Standard library only (python-chess is not a dependency). It needs the piece placement only: no side to
move, so no check or en passant rules. A valid board is plausible, not necessarily right: most reading
errors (a piece swapped, moved or missing) still give a valid board.
"""
from __future__ import annotations

from collections import Counter
from typing import NamedTuple

from .fen import board_to_grid, extract_board


class Validation(NamedTuple):
    valid: bool
    reason: str  # "ok" when valid


def promoted_pieces(counts: Counter, light_bishops: int, dark_bishops: int) -> int:
    """Fewest promotions needed. counts uses lowercase letters, for one side. The two original
    bishops stand on opposite square colours, so two bishops on the same colour need a promotion."""
    return (max(0, counts["q"] - 1) + max(0, counts["r"] - 2) + max(0, counts["n"] - 2)
            + max(0, light_bishops - 1) + max(0, dark_bishops - 1))


def validate(text: str) -> Validation:
    """Check the board found in the model output (same extraction as fen.score)."""
    grid = board_to_grid(extract_board(text))
    if grid is None:
        return Validation(False, "malformed")
    if any(p in "pP" for p in grid[0] + grid[7]):
        return Validation(False, "pawn_on_back_rank")
    for side, is_side in (("white", str.isupper), ("black", str.islower)):
        squares = [(r, f, p.lower()) for r, row in enumerate(grid) for f, p in enumerate(row) if is_side(p)]
        counts = Counter(p for _, _, p in squares)
        if counts["k"] != 1:
            return Validation(False, f"{side}_kings")
        if len(squares) > 16:
            return Validation(False, f"{side}_too_many_pieces")
        if counts["p"] > 8:
            return Validation(False, f"{side}_too_many_pawns")
        bishops = Counter((r + f) % 2 for r, f, p in squares if p == "b")
        if promoted_pieces(counts, bishops[0], bishops[1]) > 8 - counts["p"]:
            return Validation(False, f"{side}_impossible_promotions")
    return Validation(True, "ok")
