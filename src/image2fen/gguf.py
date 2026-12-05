"""Run a GGUF model + mmproj through llama-mtmd-cli with the same inputs as the HF evaluation.

See docs/hf_vs_gguf_preprocessing.md for the differences between the two paths.
"""
from __future__ import annotations

import re
import subprocess
import tempfile
from pathlib import Path

from PIL import Image

from .data import MAX_NEW_TOKENS, PROMPT, FenSFTDataset
from .fen import board_to_grid

DEFAULT_CLI = Path.home() / "llama.cpp/build/bin/llama-mtmd-cli"

# A whole run of ranks, however many, not glued to a word or a path. "User" or "b/k.gguf" do not match.
_RANKS_RE = re.compile(r"(?<![\w./-])[pnbrqkPNBRQK1-8]+(?:/[pnbrqkPNBRQK1-8]*)+(?![\w.-])")


def parse_output(stdout: str) -> tuple[str, bool]:
    """Find the board in the whole output: (text, truncated).

    Returns the candidate with the most ranks, the last one on a tie. Never repairs it: a board cut
    short stays invalid. truncated: it is a correct start of a board (fewer than 8 ranks, or a short
    last rank). If nothing looks like a board, returns the last non-empty line, not truncated.
    """
    found = [m.group(0) for m in _RANKS_RE.finditer(stdout)]
    if not found:
        lines = [line.strip() for line in stdout.splitlines() if line.strip()]
        return (lines[-1] if lines else ""), False
    best = max(enumerate(found), key=lambda x: (x[1].count("/"), x[0]))[1]
    return best, is_truncated(best)


def is_truncated(board: str) -> bool:
    if board_to_grid(board) is not None:
        return False
    ranks = board.split("/")
    widths = [sum(int(c) if c.isdigit() else 1 for c in r) for r in ranks]
    return len(ranks) <= 8 and all(w == 8 for w in widths[:-1]) and widths[-1] <= 8


_TIMINGS = {
    "encode_ms": re.compile(r"mtmd batch encoding done in (\d+) ms"),
    "image_decode_ms": re.compile(r"image decoded \(batch 1/1\) in (\d+) ms"),
    "image_tokens": re.compile(r"decoding image batch 1/1, n_tokens_batch = (\d+)"),
    "prompt_ms": re.compile(r"prompt eval time =\s+([\d.]+) ms"),
    "eval_ms": re.compile(r"\beval time =\s+([\d.]+) ms /\s+\d+ runs"),
    "eval_runs": re.compile(r"\beval time =\s+[\d.]+ ms /\s+(\d+) runs"),
}


def parse_timings(stderr: str) -> dict:
    """Step timings from the llama-mtmd-cli log; prompt and eval times only appear with -lv 4."""
    out = {}
    for k, rx in _TIMINGS.items():
        m = rx.search(stderr)
        if m:
            out[k] = float(m.group(1))
    if out.get("eval_runs"):
        out["ms_per_token"] = out["eval_ms"] / out["eval_runs"]
    return out


def build_command(cli, model, mmproj, image, threads: int | str = 2, template: Path | None = None,
                  extra: list[str] | None = None) -> list[str]:
    """Greedy decoding, as in infer.predict. llama-mtmd-cli puts the image before the prompt."""
    cmd = [str(cli), "-m", str(model), "--mmproj", str(mmproj), "--image", str(image), "-p", PROMPT,
           "--temp", "0", "-n", str(MAX_NEW_TOKENS), "-t", str(threads), *(extra or [])]
    if template:
        cmd += ["--jinja", "--chat-template", Path(template).read_text()]
    return cmd


def run_image(img: Image.Image, timeout: float | None = None, **cmd_args) -> dict:
    """Run llama-mtmd-cli on an image that is already resized (data.resize_board), saved losslessly."""
    with tempfile.TemporaryDirectory() as tmp:
        image = Path(tmp) / "board.png"
        img.save(image)
        p = subprocess.run(build_command(image=image, **cmd_args), capture_output=True, text=True,
                           timeout=timeout)
    if p.returncode != 0:
        raise RuntimeError(f"llama-mtmd-cli failed ({p.returncode}): {p.stderr[-2000:]}")
    pred, truncated = parse_output(p.stdout)
    return {"pred": pred, "raw": p.stdout, "truncated": truncated, "timings": parse_timings(p.stderr)}


def predict_gguf(ds: FenSFTDataset, i: int, **cmd_args) -> dict:
    """Resize image i exactly like the HF path and run llama-mtmd-cli on it."""
    r = run_image(ds.load_image(i, train=False), **cmd_args)
    return {"image": ds.rows[i]["image"], "target": ds.rows[i]["fen"], **r}
