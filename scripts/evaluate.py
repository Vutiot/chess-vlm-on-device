"""Evaluate a base model or a trained LoRA dir on val or test."""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import yaml  # noqa: E402
import unsloth  # noqa: E402, F401  (must be imported before transformers)

from image2fen.data import FenSFTDataset, read_manifest  # noqa: E402
from image2fen.infer import evaluate, load_for_eval  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("model", help="HF id or path to a saved lora/ dir")
ap.add_argument("--split", default="test")
ap.add_argument("--n", type=int, default=1000)
ap.add_argument("--image-size", type=int, default=None, help="overrides image_size from --config")
ap.add_argument("--data-dir", type=Path, default=ROOT / "data")
ap.add_argument("--load-in-4bit", action="store_true")
ap.add_argument("--max-soft-tokens", type=int, default=None, help="Gemma 4 image-token budget")
ap.add_argument("--config", type=Path, default=None, help="training yaml: reuse its image settings")
a = ap.parse_args()
if not a.config and not a.image_size:
    ap.error("pass the training --config (or --image-size): the size depends on the model, e.g. 448 for Gemma, 512 for SmolVLM")

cfg = yaml.safe_load(a.config.read_text()) if a.config else {}
if a.max_soft_tokens:
    cfg["max_soft_tokens"] = a.max_soft_tokens
a.image_size = a.image_size or cfg["image_size"]
model, processor = load_for_eval(a.model, cfg, a.load_in_4bit)
ds = FenSFTDataset(read_manifest(a.data_dir / f"{a.split}.jsonl"), image_size=a.image_size)
log = Path(a.model) / f"{a.split}_preds.jsonl" if Path(a.model).exists() else None
res = evaluate(model, processor, ds, a.n, log)
print(json.dumps(res, indent=2))
