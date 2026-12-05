"""Evaluate a GGUF model + mmproj with llama-mtmd-cli on N images (exact / squares / valid).

Images, prompt, greedy decoding and token limit are the same as in the HF evaluation. See
docs/hf_vs_gguf_preprocessing.md, which also covers what must be fixed in the GGUF files themselves.
"""
import argparse
import json
import shlex
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import yaml  # noqa: E402

from image2fen.data import FenSFTDataset, read_manifest  # noqa: E402
from image2fen.fen import score  # noqa: E402
from image2fen.gguf import DEFAULT_CLI, predict_gguf  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("model")
ap.add_argument("mmproj")
ap.add_argument("--config", type=Path, required=True, help="training yaml: gives image_size")
ap.add_argument("--n", type=int, default=50)
ap.add_argument("--split", default="val")
ap.add_argument("--data-dir", type=Path, default=Path.home() / "data/image2fen")
ap.add_argument("--threads", default="2")
ap.add_argument("--out", type=Path, help="write one JSON line per image")
ap.add_argument("--template", type=Path, help="jinja chat template (configs/smolvlm.jinja, configs/gemma4_nothink.jinja)")
ap.add_argument("--extra", default="", help="extra llama-mtmd-cli args, e.g. Gemma 4: --image-min-tokens 256 --image-max-tokens 256")
ap.add_argument("--cli", type=Path, default=DEFAULT_CLI)
a = ap.parse_args()

image_size = yaml.safe_load(a.config.read_text())["image_size"]
ds = FenSFTDataset(read_manifest(a.data_dir / f"{a.split}.jsonl", a.n), image_size=image_size)
tot = {"exact": 0.0, "squares": 0.0, "valid": 0.0}
timings: dict[str, list[float]] = {}
truncated, t0 = 0, time.time()
out = open(a.out, "w") if a.out else None
for i in range(len(ds)):
    r = predict_gguf(ds, i, cli=a.cli, model=a.model, mmproj=a.mmproj, threads=a.threads,
                     template=a.template, extra=shlex.split(a.extra))
    s = score(r["pred"], r["target"])
    truncated += r["truncated"]
    for k, v in r["timings"].items():
        timings.setdefault(k, []).append(v)
    for k in tot:
        tot[k] += s[k]
    if out:
        out.write(json.dumps({**r, **s}) + "\n")
        out.flush()
    print(i + 1, {k: round(v / (i + 1), 4) for k, v in tot.items()}, "TRUNCATED" if r["truncated"] else "", flush=True)
res = {k: v / len(ds) for k, v in tot.items()}
res |= {f"median_{k}": statistics.median(v) for k, v in timings.items()}
res |= {"n": len(ds), "truncated": truncated, "sec_per_image": (time.time() - t0) / len(ds),
        "model": a.model, "mmproj": a.mmproj}
print("RESULT", json.dumps(res))
