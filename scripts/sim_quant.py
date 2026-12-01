"""Simulate llama.cpp weight quantization (Q8_0, Q4-block) on the merged language model and
measure exact-match, without llama.cpp. Vision tower + projector stay 16-bit (= mmproj f16).

Q8_0: blocks of 32 along the input dim, symmetric int8, one scale per block (exactly llama.cpp's
scheme). Q4: blocks of 32, asymmetric 4-bit with scale+min (= Q4_1, a close stand-in for Q4_K whose
sub-blocks are also 32 wide; Q4_K_M keeps some tensors in Q6_K, so this is slightly pessimistic).
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import torch  # noqa: E402
import yaml  # noqa: E402
from unsloth import FastVisionModel  # noqa: E402

from image2fen.data import FenSFTDataset, read_manifest  # noqa: E402
from image2fen.infer import evaluate  # noqa: E402
from image2fen.revisions import unsloth_model  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("model")
ap.add_argument("--config", type=Path, required=True)
ap.add_argument("--data-dir", type=Path, required=True)
ap.add_argument("--split", default="test")
ap.add_argument("--n", type=int, default=200)
ap.add_argument("--quants", nargs="+", default=["f16", "q8_0", "q4"])
ap.add_argument("--out", type=Path, required=True)
ap.add_argument("--scope", choices=["lm", "vision"], default="lm", help="which part to quantize (the other stays 16-bit)")
a = ap.parse_args()
cfg = yaml.safe_load(open(a.config))


def q8_0(w):
    b = w.float().reshape(-1, 32)
    s = b.abs().amax(1, keepdim=True).clamp(min=1e-12) / 127
    return ((b / s).round().clamp(-127, 127) * s).reshape(w.shape).to(w.dtype)


def q4(w):
    b = w.float().reshape(-1, 32)
    lo, hi = b.amin(1, keepdim=True), b.amax(1, keepdim=True)
    s = (hi - lo).clamp(min=1e-12) / 15
    return (((b - lo) / s).round().clamp(0, 15) * s + lo).reshape(w.shape).to(w.dtype)


model, processor = FastVisionModel.from_pretrained(**unsloth_model(a.model, False), load_in_4bit=False)
model = model.merge_and_unload() if hasattr(model, "merge_and_unload") else model
for k, v in (cfg.get("image_processor") or {}).items():
    setattr(processor.image_processor, k, v)
FastVisionModel.for_inference(model)

def is_vision(n):
    return any(k in n for k in ("vision", "connector", "projector"))


lin = {n: m for n, m in model.named_modules()
       if isinstance(m, torch.nn.Linear) and is_vision(n) == (a.scope == "vision")
       and m.weight.shape[1] % 32 == 0}
print(f"{len(lin)} {a.scope} linear layers quantized", file=sys.stderr)
orig = {n: m.weight.data.clone() for n, m in lin.items()}

ds = FenSFTDataset(read_manifest(a.data_dir / f"{a.split}.jsonl"), image_size=cfg["image_size"])
res = {}
for q in a.quants:
    for n, m in lin.items():
        m.weight.data = {"f16": lambda w: w, "q8_0": q8_0, "q4": q4}[q](orig[n])
    res[q] = evaluate(model, processor, ds, a.n, a.out.parent / f"simq_{a.scope}_{q}_preds.jsonl")
    print(q, res[q], flush=True)
json.dump(res, open(a.out, "w"), indent=2)
