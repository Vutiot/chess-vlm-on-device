"""Datasets declared in YAML (configs/datasets/) and saved prediction files."""
from __future__ import annotations

import csv
import json
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[3]


def _path(p: str) -> Path:
    path = Path(p).expanduser()
    return path if path.is_absolute() else ROOT / path


def load_dataset(config: Path, n: int | None = None) -> tuple[dict, list[dict]]:
    """Read a dataset YAML: (settings, first n rows as {"image", "fen"}).

    `manifest` is a .jsonl file, or a .csv file with images under `image_dir`. n defaults to the YAML's n.
    """
    cfg = yaml.safe_load(Path(config).read_text())
    manifest, n = _path(cfg["manifest"]), n or cfg.get("n")
    if manifest.suffix == ".csv":
        image_dir = _path(cfg["image_dir"])
        with open(manifest, newline="") as f:
            rows = [{"image": str(image_dir / r["image"]), "fen": r["fen"]} for r in csv.DictReader(f)]
    else:
        with open(manifest) as f:
            rows = [json.loads(line) for line in f]
    if not rows:
        raise ValueError(f"{manifest} is empty")
    if n and len(rows) < n:
        raise ValueError(f"{manifest} has {len(rows)} rows, {n} needed")
    return cfg, rows[:n] if n else rows


def load_predictions(path: Path) -> list[dict]:
    """Saved predictions as {"pred", "target"}. Accepts infer.evaluate files ("target") and the older
    eval_gguf.py files ("fen"). `pred` is used, not `raw`: it is already extracted from the output."""
    with open(path) as f:
        rows = [json.loads(line) for line in f]
    return [{"pred": r["pred"], "target": r["target"] if "target" in r else r["fen"]} for r in rows]


def check_alignment(predictions: list[dict], rows: list[dict]) -> None:
    """Predictions must follow the dataset order, otherwise they come from another dataset or subset."""
    if len(predictions) != len(rows):
        raise ValueError(f"{len(predictions)} predictions for {len(rows)} dataset rows")
    for i, (p, r) in enumerate(zip(predictions, rows)):
        if p["target"] != r["fen"]:
            raise ValueError(f"prediction {i}: target {p['target']} but the dataset has {r['fen']}")
