"""Tests for the phone benchmark scripts (standard library only on the phone side)."""
import importlib.util
import json
import math
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts/pixel" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_cli_log_timings():
    log = """0.02.242 I mtmd batch encoding done in 1769 ms
0.04.087 I mtmd batch encoding done in 1709 ms
image slice encoded in 10 ms
llama_perf_context_print:        load time =     120.50 ms
llama_perf_context_print: prompt eval time =    9300.00 ms /   352 tokens (   26.42 ms per token)
llama_perf_context_print:        eval time =     400.00 ms /    35 runs   (   11.43 ms per token)
"""
    t = load("phone_bench").parse_cli_log(log)
    assert t["image_encode_ms"] == 1769 + 1709 + 10
    assert (t["load_ms"], t["prompt_ms"], t["prompt_tokens"]) == (120.5, 9300.0, 352)
    assert (t["predicted_ms"], t["predicted_tokens"]) == (400.0, 35)
    assert t["predicted_per_second"] == pytest.approx(87.5)
    assert load("phone_bench").parse_cli_log("nothing here") == {}


def test_server_timings_keep_only_known_fields():
    r = {"timings": {"prompt_n": 352, "prompt_ms": 9351.7, "predicted_n": 36, "predicted_ms": 405.3,
                     "predicted_per_second": 86.4, "cache_n": 0}}
    assert load("phone_bench").server_timings(r) == {
        "prompt_tokens": 352, "prompt_ms": 9351.7, "predicted_tokens": 36, "predicted_ms": 405.3,
        "predicted_per_second": 86.4}
    assert load("phone_bench").server_timings({}) == {}


def test_phone_script_needs_only_the_standard_library():
    """It runs in Termux, where only python is installed."""
    import ast
    import sys

    tree = ast.parse((ROOT / "scripts/pixel/phone_bench.py").read_text())
    modules = {a.name.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}
    modules |= {n.module.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)}
    assert modules <= set(sys.stdlib_module_names)


@pytest.mark.parametrize("b, c, p", [(0, 0, 1.0), (3, 3, 1.0), (0, 5, 0.0625), (1, 6, 0.125)])
def test_mcnemar_exact(b, c, p):
    pytest.importorskip("yaml")
    pytest.importorskip("PIL")
    assert load("compare_phone_vm").mcnemar_p(b, c) == pytest.approx(p)


def test_bundle_prompt_matches_the_evaluation():
    pytest.importorskip("PIL")
    from image2fen.data import MAX_NEW_TOKENS, PROMPT
    from image2fen.gguf import build_command

    source = (ROOT / "scripts/pixel/phone_bench.py").read_text()
    cmd = build_command("cli", "m", "p", "img")
    assert cmd[cmd.index("-n") + 1] == str(MAX_NEW_TOKENS) and cmd[cmd.index("--temp") + 1] == "0"
    assert '"-p", INFO["prompt"], "--temp", "0", "-n", str(INFO["max_new_tokens"])' in source
    builder = (ROOT / "scripts/pixel/make_pixel_bundle.py").read_text()
    assert '"prompt": PROMPT, "max_new_tokens": MAX_NEW_TOKENS' in builder and PROMPT and not math.isnan(MAX_NEW_TOKENS)
