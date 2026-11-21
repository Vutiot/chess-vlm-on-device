"""Evaluate a GGUF model + mmproj with llama-mtmd-cli on N val images (exact / squares / valid)."""
import argparse, shlex, json, subprocess, sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "src"))
from image2fen.fen import score  # noqa
ap = argparse.ArgumentParser()
ap.add_argument("model"); ap.add_argument("mmproj"); ap.add_argument("--n", type=int, default=50)
ap.add_argument("--split", default="val"); ap.add_argument("--threads", default="2"); ap.add_argument("--out")
ap.add_argument("--extra", default="", help="extra llama-mtmd-cli args, e.g. Gemma 4: --jinja --image-min-tokens 256 --image-max-tokens 256")
ap.add_argument("--template", help="jinja chat template file (Gemma 4: configs/gemma4_nothink.jinja, implies --jinja)")
ap.add_argument("--cli", default=str(Path.home() / "llama.cpp/build/bin/llama-mtmd-cli"))
a = ap.parse_args()
rows = [json.loads(l) for l in open(Path.home() / f"data/image2fen/{a.split}.jsonl")][: a.n]
tot = {"exact": 0.0, "squares": 0.0, "valid": 0.0}; t0 = time.time(); out = open(a.out, "w") if a.out else None
for i, r in enumerate(rows):
    p = subprocess.run([a.cli, "-m", a.model, "--mmproj", a.mmproj, "--image", r["image"], "-p",
                        "Give the FEN piece placement of this chess board.", "--temp", "0", "-n", "100",
                        "-t", a.threads] + shlex.split(a.extra) + (["--jinja", "--chat-template", open(a.template).read()] if a.template else []), capture_output=True, text=True).stdout.strip().split("\n")[-1].strip()
    s = score(p, r["fen"])
    for k in tot: tot[k] += s[k]
    if out: out.write(json.dumps({"pred": p, "fen": r["fen"], **s}) + "\n"); out.flush()
    print(i + 1, {k: round(v / (i + 1), 4) for k, v in tot.items()}, flush=True)
res = {k: v / len(rows) for k, v in tot.items()} | {"n": len(rows), "sec_per_image": (time.time() - t0) / len(rows),
       "model": a.model, "mmproj": a.mmproj}
print("RESULT", json.dumps(res))
