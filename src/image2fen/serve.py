"""Local demo: board image -> FEN, or "I don't know" when the board is impossible.

  python -m image2fen.serve --backend fake
  python -m image2fen.serve --backend gguf --model m.gguf --mmproj p.gguf \\
      --config configs/smolvlm_256m.yaml --template configs/smolvlm.jinja

Then open http://127.0.0.1:8000. The gguf backend has not been run with a real model yet.
There is no authentication: it listens on this machine only, keep it that way.
"""
# No "from __future__ import annotations" here: FastAPI could not resolve Request, imported locally.
import argparse
import io
import logging
import shlex
import threading
import warnings
from functools import partial
from pathlib import Path
from typing import Callable

from PIL import Image, ImageOps, UnidentifiedImageError

from .data import resize_board
from .fen import board_to_grid, extract_board, grid_to_board
from .validate import validate

MAX_BYTES = 10 * 1024 * 1024
MAX_PIXELS = 40_000_000
FAKE_FEN = "r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R"
STATIC = Path(__file__).parent / "static"
log = logging.getLogger(__name__)

# A backend takes the resized image and returns {"pred": str, "truncated": bool}.
Backend = Callable[[Image.Image], dict]


def fake_backend(img: Image.Image, pred: str = FAKE_FEN) -> dict:
    """Always the same answer, for the tests and to try the page without a model."""
    return {"pred": pred, "truncated": False}


def load_image(data: bytes) -> Image.Image:
    """Decode an upload. Raises ValueError if it is not an acceptable image."""
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", Image.DecompressionBombWarning)  # checked just below
            img = Image.open(io.BytesIO(data))
        if img.width * img.height > MAX_PIXELS:  # the header is enough: nothing is decoded yet
            raise ValueError("image too large")
        return ImageOps.exif_transpose(img).convert("RGB")  # phones store the rotation in EXIF
    except (UnidentifiedImageError, Image.DecompressionBombError, OSError, SyntaxError) as e:
        raise ValueError("not a readable image") from e


def lichess_url(board: str) -> str:
    """Analysis link. The image does not say whose turn it is: white to move, no castling."""
    return f"https://lichess.org/analysis/{board}_w_-_-_0_1"


def build_answer(result: dict) -> dict:
    """Abstain on an impossible or truncated board. `candidate` is what the model wrote, for debugging."""
    candidate = extract_board(result["pred"])
    check = validate(candidate)
    if result.get("truncated") or not check.valid:
        reason = "truncated" if result.get("truncated") else check.reason
        return {"status": "abstain", "message": "Je ne sais pas", "reason": reason, "fen": None,
                "lichess_url": None, "candidate": candidate}
    board = grid_to_board(board_to_grid(candidate))
    return {"status": "ok", "message": "Plateau lu, à vérifier", "reason": "ok", "fen": board,
            "lichess_url": lichess_url(board), "candidate": candidate}


def create_app(backend: Backend, image_size: int, name: str = "fake"):
    from fastapi import FastAPI, HTTPException, Request
    from fastapi.responses import FileResponse
    from starlette.concurrency import run_in_threadpool

    app = FastAPI(title="Image2FEN demo")
    lock = threading.Lock()  # one inference at a time: the model uses most of the CPU and RAM

    def infer(img: Image.Image) -> dict:
        with lock:
            return backend(resize_board(img, image_size))

    @app.get("/")
    def index():
        return FileResponse(STATIC / "index.html")

    @app.get("/health")
    def health():
        return {"status": "ok", "backend": name}

    @app.post("/fen")
    async def fen(request: Request):
        """The request body is the image file itself (no form)."""
        data = bytearray()
        async for chunk in request.stream():
            data += chunk
            if len(data) > MAX_BYTES:
                raise HTTPException(413, "image too large (10 MB at most)")
        try:
            img = await run_in_threadpool(load_image, bytes(data))
        except ValueError as e:
            raise HTTPException(400, str(e)) from e
        try:
            result = await run_in_threadpool(infer, img)
        except Exception as e:  # details (paths, command line) go to the log, not to the client
            log.exception("inference failed")
            raise HTTPException(502, "inference failed, see the server log") from e
        return {**build_answer(result), "backend": name}

    return app


def main(argv: list[str] | None = None) -> None:
    import uvicorn
    import yaml

    from .gguf import DEFAULT_CLI, run_image

    ap = argparse.ArgumentParser(prog="python -m image2fen.serve", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--backend", choices=["fake", "gguf"], default="fake")
    ap.add_argument("--model")
    ap.add_argument("--mmproj")
    ap.add_argument("--config", type=Path, help="training yaml: gives image_size")
    ap.add_argument("--template", type=Path)
    ap.add_argument("--extra", default="", help="extra llama-mtmd-cli arguments")
    ap.add_argument("--threads", default="2")
    ap.add_argument("--timeout", type=float, default=300, help="seconds per image")
    ap.add_argument("--cli", type=Path, default=DEFAULT_CLI)
    ap.add_argument("--port", type=int, default=8000)
    a = ap.parse_args(argv)
    backend, size = fake_backend, 512
    if a.backend == "gguf":
        if not (a.model and a.mmproj and a.config):
            ap.error("--backend gguf needs --model, --mmproj and --config")
        size = yaml.safe_load(a.config.read_text())["image_size"]
        backend = partial(run_image, timeout=a.timeout, cli=a.cli, model=a.model, mmproj=a.mmproj,
                          threads=a.threads, template=a.template, extra=shlex.split(a.extra))
    uvicorn.run(create_app(backend, size, a.backend), host="127.0.0.1", port=a.port)


if __name__ == "__main__":
    main()
