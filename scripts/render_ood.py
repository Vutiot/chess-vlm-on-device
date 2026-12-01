"""Render N synthetic boards for out-of-distribution tests, with a manifest for image2fen.eval.

  python scripts/render_ood.py --n 200 --out-dir ~/data/image2fen/ood_rendered
  python -m image2fen.eval --dataset configs/datasets/ood_rendered.yaml ...

Positions: --fens (one FEN per line), otherwise hand-written positions changed at random (not Kaggle).
Pieces: the DejaVu Sans font (free licence), or --pieces-dir with your own PNG files (wK.png ... bP.png).
Nothing is downloaded. Free piece sets to check before use (read the licence of each set at its source,
with its credit and share-alike terms, before publishing images made with it):
  - cburnett, by Colin M.L. Burnett (Wikimedia Commons, also used by Lichess): CC BY-SA among others;
  - the other sets of the lichess-org/lila repository: each has its own licence, listed in COPYING.md,
    and some are not free for every use.
They are SVG files: convert them to PNG first. Chess.com piece sets are not free.
"""
import argparse
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from image2fen.fen import board_to_grid  # noqa: E402
from image2fen.render import PIECE_STYLES, THEMES, distort, draw_board, find_font, load_pieces, random_position  # noqa: E402

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--n", type=int, default=200)
ap.add_argument("--out-dir", type=Path, required=True, help="must not contain a manifest yet")
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--fens", type=Path, help="text file, one FEN per line")
ap.add_argument("--pieces-dir", type=Path)
ap.add_argument("--font", type=Path, help="font with chess symbols (default: DejaVu Sans)")
ap.add_argument("--strength", type=float, default=1.0, help="0 (only a margin and JPEG) to 1")
a = ap.parse_args()
if not 0 <= a.strength <= 1:
    ap.error("--strength must be between 0 and 1")

manifest = a.out_dir / "manifest.jsonl"
if manifest.exists():
    sys.exit(f"{manifest} already exists: choose another --out-dir")
fens = None
if a.fens:
    fens = [line.split()[0] for line in a.fens.read_text().splitlines() if line.strip()]
    bad = [f for f in fens if board_to_grid(f) is None]
    if bad or not fens:
        sys.exit(f"no usable FEN, or malformed ones: {bad[:3]}")
pieces = load_pieces(a.pieces_dir) if a.pieces_dir else None
font = None if pieces else (a.font or find_font())
rng = random.Random(a.seed)
(a.out_dir / "img").mkdir(parents=True, exist_ok=True)
with open(manifest, "w") as f:
    for i in range(a.n):
        fen = fens[i % len(fens)] if fens else random_position(rng)
        theme, style = rng.choice(list(THEMES)), rng.choice(list(PIECE_STYLES))
        img = draw_board(fen, theme, style, rng.choice([48, 64, 80]), font, pieces)
        img, settings = distort(img, rng, a.strength)
        path = (a.out_dir / "img" / f"{i:05d}.png").resolve()
        img.save(path)
        f.write(json.dumps({"image": str(path), "fen": fen, "theme": theme,
                            "pieces": str(a.pieces_dir) if pieces else style, **settings}) + "\n")
print(f"{a.n} images, {manifest}")
