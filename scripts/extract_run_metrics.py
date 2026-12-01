"""Collect the numbers the plots need from logs/ (not in git) into results/run_metrics.json.

Scores come from the evaluation logs; train_runtime_s and peak_mem_GB from the training logs.
Only needed when logs change: the plot scripts read the JSON file.
"""
import ast
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LOGS = ROOT / "logs"

# Kaggle 10k runs of 2026-11-09 (val is in results/runs/<run>/val_metrics.json).
SCORES = {
    "gemma4-e2b-fen_20261109-0759": {"train": "train200_gemma4_e2b.log", "test": "test1000_gemma4_e2b.log"},
    "smolvlm-256m-fen_20261109-0943": {"train": "train200_smolvlm_256m.log", "test": "test1000_smolvlm_256m.log"},
}
# Unsloth vs HF: run -> (training log, log with the peak VRAM). Unsloth's peak was measured afterwards
# on separate 30-step runs (scripts/oneoff/queue_vram_unsloth.sh).
TRAIN = {
    "smolvlm-256m-fen_20261120-1351": ("run10k_eval_smolvlm_256m.log", "vram_unsloth_smolvlm_256m.log"),
    "smolvlm-256m-fen-hf_20261120-2235": ("hf_lora_smolvlm_256m_clean.log",) * 2,
    "smolvlm-256m-fen-hf-full_20261120-2146": ("hf_full_smolvlm_256m.log",) * 2,
    "gemma4-e2b-qat-fen_20261120-1742": ("run10k_eval_gemma4_e2b_qat.log", "vram_unsloth_gemma4_e2b_qat.log"),
    "gemma4-e2b-qat-fen-hf_20261121-0053": ("hf_qlora_gemma4_e2b.log",) * 2,
    "gemma4-e2b-qat-fen-hf6_20261121-0714": ("hf_partial6_gemma4_e2b_qat.log",) * 2,
}
# This run crashed on its final save (disk full) and was resumed from step 500: its log only holds the
# resumed part, so use the wall time of the first pass through step 625 (5 h 19 min 40 s).
RUNTIME_OVERRIDE = {"gemma4-e2b-qat-fen-hf6_20261121-0714": 19180.0}


def read(name: str) -> str:
    return (LOGS / name).read_text()


def json_result(text: str) -> dict:
    """evaluate.py prints its result as an indented JSON object at the end of the log."""
    return json.loads(text[text.rindex("\n{") + 1:])


def train_runtime(text: str) -> float:
    """The trainer prints its summary as a Python dict."""
    return float(ast.literal_eval(re.search(r"\{'train_runtime':[^}]*\}", text).group(0))["train_runtime"])


res: dict = {"scores": {}, "training": {}}
for run, logs in SCORES.items():
    res["scores"][run] = {split: json_result(read(name)) for split, name in logs.items()}
for run, (train_log, mem_log) in TRAIN.items():
    text = read(train_log)
    logged = ast.literal_eval(re.search(r"^val (\{.*\})", text, re.M).group(1))
    saved = json.loads((ROOT / "results/runs" / run / "val_metrics.json").read_text())
    assert logged == saved, f"{run}: the log and val_metrics.json disagree"
    res["training"][run] = {
        "train_runtime_s": RUNTIME_OVERRIDE.get(run) or train_runtime(text),
        "peak_mem_GB": float(re.search(r"peak_mem_GB ([0-9.]+)", read(mem_log)).group(1)),
    }
out = ROOT / "results/run_metrics.json"
out.write_text(json.dumps(res, indent=1) + "\n")
print("written", out)
