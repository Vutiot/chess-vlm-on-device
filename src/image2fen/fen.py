"""FEN helpers: parsing labels, normalising model output, scoring predictions."""
from __future__ import annotations

import re

PIECES = set("pnbrqkPNBRQK")
_FEN_BOARD_RE = re.compile(r"[pnbrqkPNBRQK1-8]+(?:/[pnbrqkPNBRQK1-8]+){7}")


def label_from_filename(name: str) -> str:
    """koryakinp/chess-positions encodes the board in the file name: '1b1B1b2-2pK2q1-...-8.jpeg'."""
    stem = name.rsplit("/", 1)[-1].rsplit("\\", 1)[-1].rsplit(".", 1)[0]
    return stem.replace("-", "/")


def board_to_grid(board: str) -> list[list[str]] | None:
    """Expand the placement field of a FEN into an 8x8 grid ('.' = empty). None if malformed."""
    ranks = board.split("/")
    if len(ranks) != 8:
        return None
    grid = []
    for rank in ranks:
        row: list[str] = []
        for ch in rank:
            if ch.isdigit():
                row.extend("." * int(ch))
            elif ch in PIECES:
                row.append(ch)
            else:
                return None
        if len(row) != 8:
            return None
        grid.append(row)
    return grid


def grid_to_board(grid: list[list[str]]) -> str:
    out = []
    for row in grid:
        s, run = "", 0
        for c in row:
            if c == ".":
                run += 1
            else:
                s += (str(run) if run else "") + c
                run = 0
        out.append(s + (str(run) if run else ""))
    return "/".join(out)


def extract_board(text: str) -> str:
    """Pull the piece-placement field out of whatever the model generated."""
    text = text.strip().strip("`").strip()
    m = _FEN_BOARD_RE.search(text)
    return m.group(0) if m else text.split()[0] if text else ""


def score(pred_text: str, target: str) -> dict:
    """exact: whole board right; squares: fraction of the 64 squares right (0 if invalid FEN)."""
    pred = extract_board(pred_text)
    pg, tg = board_to_grid(pred), board_to_grid(target)
    assert tg is not None, f"bad target {target}"
    if pg is None:
        return {"exact": 0.0, "squares": 0.0, "valid": 0.0}
    ok = sum(p == t for pr, tr in zip(pg, tg) for p, t in zip(pr, tr))
    return {"exact": float(grid_to_board(pg) == target), "squares": ok / 64, "valid": 1.0}
