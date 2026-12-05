"""Tests for image2fen.gguf: no llama.cpp and no model (the subprocess is faked)."""
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

pytest.importorskip("PIL")
from PIL import Image  # noqa: E402

from image2fen import gguf  # noqa: E402
from image2fen.data import MAX_NEW_TOKENS, PROMPT, FenSFTDataset  # noqa: E402
from image2fen.fen import score  # noqa: E402

BOARD = "8/6r1/8/1R6/8/8/4K3/3r2k1"
ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("stdout", [
    f"\n {BOARD}\n\n",
    f"{BOARD}\n\nllama_perf: total time = 12.3 ms / 45 tokens\n",  # text after the answer
    f"main: loading model: outputs/run/b/k.gguf\nencoding 1/17\n{BOARD}<end_of_utterance>\n",
    f"The FEN is {BOARD} w - - 0 1",
])
def test_parse_output_finds_the_board_anywhere(stdout):
    assert gguf.parse_output(stdout) == (BOARD, False)


@pytest.mark.parametrize("text, truncated", [
    (BOARD[:-1], True),                      # real SmolVLM Q8_0 error: the last "1" is missing
    ("8/6r1/8/1R6", True),
    ("8/6r1/8/1R6/", True),
    ("1rK5/6B1/2RPPPr1p/1Q6/8/1PR4p/4kB2/6r1", False),  # extra pawn: wrong, not truncated
    ("8/7n/8/pK6/8/1B5q/2B3k1", True),      # a missing rank looks the same as a truncated board
    ("8/8/8/8/8/8/8/8/8", False),
])
def test_parse_output_reports_truncation_and_never_repairs(text, truncated):
    assert gguf.parse_output(text + "\n") == (text, truncated)
    assert score(text, BOARD)["exact"] == 0.0


def test_parse_output_without_a_board():
    assert gguf.parse_output("noise\nno idea\n\n") == ("no idea", False)
    assert gguf.parse_output("") == ("", False)


def test_parse_output_keeps_the_longest_then_the_last_candidate():
    other = "8/8/8/8/8/8/8/K1k5"
    assert gguf.parse_output(f"{other}\n{BOARD}\n4/4\n") == (BOARD, False)


@pytest.mark.parametrize("size", [448, 512])
def test_image_sent_to_llama_cpp_is_the_hf_image(tmp_path, monkeypatch, size):
    src = tmp_path / "board.png"
    Image.effect_noise((400, 400), 60).convert("RGB").save(src)
    ds = FenSFTDataset([{"image": str(src), "fen": BOARD}], image_size=size)
    seen = {}

    def fake_run(cmd, **kwargs):
        with Image.open(cmd[cmd.index("--image") + 1]) as img:
            seen.update(cmd=cmd, size=img.size, pixels=img.convert("RGB").tobytes())
        return SimpleNamespace(returncode=0, stdout=f"{BOARD}\n", stderr="")

    monkeypatch.setattr(subprocess, "run", fake_run)
    r = gguf.predict_gguf(ds, 0, cli="cli", model="m.gguf", mmproj="p.gguf")
    assert seen["size"] == (size, size)
    assert seen["pixels"] == ds.load_image(0, train=False).tobytes()
    cmd = seen["cmd"]
    assert cmd[cmd.index("-p") + 1] == PROMPT
    assert cmd[cmd.index("-n") + 1] == str(MAX_NEW_TOKENS)
    assert cmd[cmd.index("--temp") + 1] == "0"
    assert (r["pred"], r["target"], r["truncated"]) == (BOARD, BOARD, False)


def test_a_failed_run_raises(tmp_path, monkeypatch):
    src = tmp_path / "board.png"
    Image.new("RGB", (8, 8)).save(src)
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: SimpleNamespace(returncode=1, stdout="", stderr="boom"))
    with pytest.raises(RuntimeError, match="boom"):
        gguf.predict_gguf(FenSFTDataset([{"image": str(src), "fen": BOARD}]), 0, cli="c", model="m", mmproj="p")


@pytest.mark.parametrize("trim", [False, True])
def test_smolvlm_template_gives_the_hf_prompt(trim):
    jinja2 = pytest.importorskip("jinja2")
    text = (ROOT / "configs/smolvlm.jinja").read_text()
    env = jinja2.Environment(trim_blocks=trim, lstrip_blocks=trim)
    got = env.from_string(text).render(messages=[{"role": "user", "content": "<image>" + PROMPT}],
                                       add_generation_prompt=True)
    # Rendered by the chat template saved with the adapter. "User:" has no space before the image.
    assert got == f"<|im_start|>User:<image>{PROMPT}<end_of_utterance>\nAssistant:"


def test_parse_timings_reads_the_cli_log():
    log = ("0.07.494.326 I mtmd batch encoding done in 4480 ms\n"
           "0.07.494.365 I decoding image batch 1/1, n_tokens_batch = 256\n"
           "0.08.172.715 I image decoded (batch 1/1) in 678 ms\n"
           "I llama_perf_context_print: prompt eval time =    5334.64 ms /   278 tokens\n"
           "I llama_perf_context_print:        eval time =    1996.91 ms /    34 runs   (58.73 ms per token)\n")
    assert gguf.parse_timings(log) == {"encode_ms": 4480.0, "image_decode_ms": 678.0, "image_tokens": 256.0,
                                       "prompt_ms": 5334.64, "eval_ms": 1996.91, "eval_runs": 34.0,
                                       "ms_per_token": 1996.91 / 34}
    assert gguf.parse_timings("") == {}
