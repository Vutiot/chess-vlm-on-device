"""Draw board images with Pillow: synthetic test boards in styles the models were not trained on.

Pieces come from a font with chess symbols (DejaVu Sans, free licence, shipped with matplotlib) or from
a folder of PNG files. Nothing is downloaded. These are drawings, not photos: they do not replace real
photos (docs/annotation_guide.md).
"""
from __future__ import annotations

import io
import math
import random
from pathlib import Path

from PIL import Image, ImageChops, ImageDraw, ImageEnhance, ImageFilter, ImageFont

from .fen import board_to_grid, grid_to_board
from .validate import validate

# Hand-written typical positions (openings, middlegames, endgames).
POSITIONS = [
    "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR",
    "rnbqkbnr/pp1ppppp/8/2p5/4P3/5N2/PPPP1PPP/RNBQKB1R",
    "r1bqkbnr/pppp1ppp/2n5/1B2p3/4P3/5N2/PPPP1PPP/RNBQK2R",
    "rnbqkb1r/ppp2ppp/4pn2/3p4/2PP4/2N5/PP2PPPP/R1BQKBNR",
    "rnbq1rk1/ppp1ppbp/3p1np1/8/2PPP3/2N2N2/PP2BPPP/R1BQK2R",
    "r2q1rk1/pp2bppp/2n1bn2/3p4/3N4/2N1B1P1/PP2PPBP/R2Q1RK1",
    "2rq1rk1/pb2bppp/1pn1pn2/8/2BP4/P1N2N2/1P2QPPP/R1BR2K1",
    "8/5pk1/6p1/8/3R4/6P1/r4P1P/6K1",
    "8/8/8/4k3/8/4K3/4P3/8",
    "6k1/5ppp/8/8/8/8/q4PPP/3Q2K1",
]

THEMES = {  # light, dark
    "wood": ("#f0d9b5", "#b58863"), "green": ("#ebecd0", "#739552"), "blue": ("#dee3e6", "#8ca2ad"),
    "grey": ("#dcdcdc", "#8f8f8f"), "purple": ("#e8dff0", "#8877b7"), "newspaper": ("#ffffff", "#c8c8c8"),
}
PIECE_STYLES = {  # white fill, black fill, outline of white, outline of black, outline width (share of a square)
    "outlined": ("#ffffff", "#202020", "#202020", "#202020", 0.03),
    "cream": ("#f8ecd2", "#4a2f1d", "#4a2f1d", "#1c110a", 0.02),
    "contrast": ("#ffffff", "#000000", "#000000", "#ffffff", 0.035),
}
SOLID = dict(zip("kqrbnp", "♚♛♜♝♞♟"))


def find_font() -> Path:
    """DejaVu Sans, from matplotlib or the system."""
    candidates = [Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf")]
    try:
        import matplotlib

        candidates.insert(0, Path(matplotlib.get_data_path()) / "fonts/ttf/DejaVuSans.ttf")
    except ImportError:
        pass
    for path in candidates:
        if path.exists():
            return path
    raise FileNotFoundError("DejaVuSans.ttf not found: install matplotlib, or pass --font or --pieces-dir")


def random_position(rng: random.Random) -> str:
    """A hand-written position with pieces removed and moved at random. It passes validate() and the
    kings do not touch, but it is not always reachable in a real game."""
    while True:
        grid = board_to_grid(rng.choice(POSITIONS))
        occupied = [(r, f) for r in range(8) for f in range(8) if grid[r][f] != "."]
        for r, f in rng.sample(occupied, rng.randint(0, len(occupied) // 2)):
            if grid[r][f] not in "kK":
                grid[r][f] = "."
        for _ in range(rng.randint(0, 8)):
            r, f = rng.choice([(r, f) for r in range(8) for f in range(8) if grid[r][f] != "."])
            r2, f2 = rng.choice([(r, f) for r in range(8) for f in range(8) if grid[r][f] == "."])
            grid[r2][f2], grid[r][f] = grid[r][f], "."
        kings = [(r, f) for r in range(8) for f in range(8) if grid[r][f] in "kK"]
        board = grid_to_board(grid)
        if validate(board).valid and max(abs(a - b) for a, b in zip(*kings)) > 1:
            return board


def load_pieces(folder: Path) -> dict[str, Image.Image]:
    """PNG files with transparency named wK.png, wQ.png, ..., bP.png (the usual naming)."""
    pieces = {}
    for p in "KQRBNPkqrbnp":
        path = Path(folder) / f"{'w' if p.isupper() else 'b'}{p.upper()}.png"
        if not path.exists():
            raise FileNotFoundError(f"missing piece image: {path}")
        pieces[p] = Image.open(path).convert("RGBA")
    return pieces


def draw_board(board: str, theme: str, style: str = "outlined", square: int = 64,
               font: Path | None = None, pieces: dict[str, Image.Image] | None = None) -> Image.Image:
    """Straight board, white at the bottom. `style` only applies to pieces drawn with the font."""
    light, dark = THEMES[theme]
    img = Image.new("RGB", (8 * square, 8 * square), light)
    draw = ImageDraw.Draw(img)
    fnt = None if pieces else ImageFont.truetype(str(font or find_font()), int(square * 0.8))
    white, black, white_line, black_line, width = PIECE_STYLES[style]
    for r, row in enumerate(board_to_grid(board)):
        for f, p in enumerate(row):
            x, y = f * square, r * square
            if (r + f) % 2:
                draw.rectangle((x, y, x + square - 1, y + square - 1), fill=dark)
            if p == ".":
                continue
            if pieces:
                sprite = pieces[p].resize((square, square), Image.LANCZOS)
                img.paste(sprite, (x, y), sprite)
            else:
                draw.text((x + square / 2, y + square / 2), SOLID[p.lower()], font=fnt, anchor="mm",
                          fill=white if p.isupper() else black, stroke_width=max(1, round(width * square)),
                          stroke_fill=white_line if p.isupper() else black_line)
    return img


def perspective_coefficients(dst: list[tuple], src: list[tuple]) -> list[float]:
    """The 8 coefficients Pillow needs (output point -> input point) to send the 4 src points to dst.
    Gaussian elimination, so that numpy is not needed."""
    m = []
    for (x, y), (u, v) in zip(dst, src):
        m.append([x, y, 1, 0, 0, 0, -u * x, -u * y, u])
        m.append([0, 0, 0, x, y, 1, -v * x, -v * y, v])
    for i in range(8):
        pivot = max(range(i, 8), key=lambda k: abs(m[k][i]))
        m[i], m[pivot] = m[pivot], m[i]
        m[i] = [a / m[i][i] for a in m[i]]
        for k in range(8):
            if k != i:
                m[k] = [a - m[k][i] * b for a, b in zip(m[k], m[i])]
    return [row[8] for row in m]


def distort(img: Image.Image, rng: random.Random, strength: float = 1.0) -> tuple[Image.Image, dict]:
    """Small rotation and perspective, uneven light, blur and JPEG, as in a photo of a screen or a book.
    The whole board stays visible and white stays at the bottom. Returns the image and its settings.
    strength is between 0 (geometry, light and blur unchanged) and 1."""
    if not 0 <= strength <= 1:
        raise ValueError("strength must be between 0 and 1")
    w, h = img.size
    # A corner moves by at most 0.5 * tan(5 deg) = 0.044 of the side (rotation) + 0.05 (perspective).
    margin = round(0.11 * w)
    angle = rng.uniform(-5, 5) * strength
    a, cx, cy = math.radians(angle), w / 2, h / 2
    src = [(0, 0), (w, 0), (w, h), (0, h)]
    dst = []
    for x, y in src:
        jx, jy = (rng.uniform(-0.05, 0.05) * strength * w for _ in range(2))
        dst.append((margin + cx + (x - cx) * math.cos(a) - (y - cy) * math.sin(a) + jx,
                    margin + cy + (x - cx) * math.sin(a) + (y - cy) * math.cos(a) + jy))
    size = (w + 2 * margin, h + 2 * margin)
    coefficients = perspective_coefficients(dst, src)
    background = tuple(rng.randint(40, 215) for _ in range(3))
    out = Image.new("RGB", size, background)
    mask = Image.new("L", img.size, 255).transform(size, Image.Transform.PERSPECTIVE, coefficients, Image.BICUBIC)
    out.paste(img.transform(size, Image.Transform.PERSPECTIVE, coefficients, Image.BICUBIC), (0, 0), mask)
    # Light falling from one side: multiply by a gradient between `shade` and 1.
    shade, side = 1 - rng.uniform(0, 0.45) * strength, rng.choice([0, 90, 180, 270])
    gradient = Image.linear_gradient("L").rotate(side).resize(size).point(lambda v: round(255 * (shade + (1 - shade) * v / 255)))
    out = ImageChops.multiply(out, Image.merge("RGB", [gradient] * 3))
    brightness = 1 + rng.uniform(-0.15, 0.15) * strength
    out = ImageEnhance.Brightness(out).enhance(brightness)
    blur = rng.uniform(0, 1.5) * strength
    out = out.filter(ImageFilter.GaussianBlur(blur))
    quality = rng.randint(50, 95)
    buf = io.BytesIO()
    out.save(buf, "JPEG", quality=quality)
    out = Image.open(io.BytesIO(buf.getvalue())).convert("RGB")
    return out, {"angle": round(angle, 2), "shade": round(shade, 3), "light_side": side,
                 "brightness": round(brightness, 3), "blur": round(blur, 2), "jpeg_quality": quality,
                 "corners": [[round(x / size[0], 4), round(y / size[1], 4)] for x, y in dst]}
