"""Score phone runs and compare them with a VM run of the same bundle (same images, same GGUF).

  python scripts/pixel/compare_phone_vm.py --bundle outputs/pixel_bundle \\
      --vm outputs/pixel_bundle/results/<vm run> --phone <phone run> [<phone run> ...]

For each run: extracts the FEN from the raw output (image2fen.gguf.parse_output, the code of the VM
evaluation), writes <run>/eval/report.json and report.md (python -m image2fen.eval --backend
predictions), then prints a table and writes comparison.json next to the first phone run.
"""
import argparse
import json
import math
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from image2fen.eval.__main__ import main as run_eval  # noqa: E402
from image2fen.gguf import parse_output  # noqa: E402


def score_run(run: Path, bundle: dict) -> dict:
    rows = [json.loads(line) for line in open(run / "predictions.jsonl")]
    info = json.loads((run / "run_info.json").read_text())
    if info["bundle"]["sha256"] != bundle["sha256"]:
        sys.exit(f"{run}: made with another bundle (GGUF checksums differ)")
    out = run / "eval"
    out.mkdir(exist_ok=True)
    with open(out / "predictions.jsonl", "w") as f:
        for r in rows:
            pred, truncated = parse_output(r["raw"])
            f.write(json.dumps({"image": r["image"], "target": r["target"], "pred": pred, "truncated": truncated}) + "\n")
    report = run_eval(["--backend", "predictions", "--dataset", str(ROOT / bundle["dataset_config"]),
                       "--predictions", str(out / "predictions.jsonl"), "--out-dir", str(out)])
    preds = [json.loads(line) for line in open(out / "predictions.jsonl")]

    def stat(key):
        values = [r[key] for r in rows if key in r]
        if not values:
            return None
        values.sort()
        return {"median": statistics.median(values), "p90": values[min(len(values) - 1, math.ceil(0.9 * len(values)) - 1)],
                "mean": statistics.fmean(values), "n": len(values)}

    return {"run": run.name, "mode": info["mode"], "threads": info["threads"], "model": info["model"],
            "label": info.get("label", ""), "device": info["device_before"].get("model") or info["device_before"]["machine"],
            "server_start_s": info.get("server_start_s"), "n": report["n"],
            "exact": report["exact"]["value"], "exact_count": report["exact"]["count"],
            "exact_ci95": report["exact"]["ci95_wilson"], "squares": report["squares"]["value"],
            "valid": report["valid"]["value"], "truncated": sum(p["truncated"] for p in preds),
            "wall_ms": stat("wall_ms"), "prompt_ms": stat("prompt_ms"), "image_encode_ms": stat("image_encode_ms"),
            "predicted_per_second": stat("predicted_per_second"), "_preds": [p["pred"] for p in preds],
            "_right": [p["pred"] == p["target"] for p in preds]}


def mcnemar_p(b: int, c: int) -> float:
    """Exact two-sided McNemar test on the images where only one of the two runs is right."""
    n = b + c
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, k) for k in range(min(b, c) + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bundle", type=Path, required=True)
    ap.add_argument("--vm", type=Path, required=True, help="run of phone_bench.py on the VM")
    ap.add_argument("--phone", type=Path, nargs="+", required=True, help="runs copied back from the phone")
    a = ap.parse_args()
    bundle = json.loads((a.bundle / "bundle_info.json").read_text())
    vm = score_run(a.vm, bundle)
    runs = [vm] + [score_run(p, bundle) for p in a.phone]
    for r in runs[1:]:
        if r["model"] != vm["model"]:
            print(f"warning: {r['run']} uses {r['model']}, the VM run {vm['model']}", file=sys.stderr)
        b = sum(x and not y for x, y in zip(r["_right"], vm["_right"]))
        c = sum(y and not x for x, y in zip(r["_right"], vm["_right"]))
        r["vs_vm"] = {"same_output": sum(x == y for x, y in zip(r["_preds"], vm["_preds"])),
                      "right_on_phone_only": b, "right_on_vm_only": c, "mcnemar_p": mcnemar_p(b, c)}

    def ms(s, key="median"):
        return "n/a" if not s else f"{s[key] / 1000:.1f} s"

    print("| Run | Device | Mode | Threads | Exact [95 % CI] | Truncated | Latency median (p90) | Prompt + image | Generation | Start |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for r in runs:
        lo, hi = r["exact_ci95"]
        gen = r["predicted_per_second"]
        start = "n/a" if r["server_start_s"] is None else f"{r['server_start_s']:.1f} s"
        print(f"| {r['run']} | {r['device']} | {r['mode']} | {r['threads']} | {r['exact_count']}/{r['n']} "
              f"[{100 * lo:.1f} ; {100 * hi:.1f}] | {r['truncated']} | {ms(r['wall_ms'])} ({ms(r['wall_ms'], 'p90')}) | "
              f"{ms(r['prompt_ms'] or r['image_encode_ms'])} | {'n/a' if not gen else f'{gen['median']:.0f} tokens/s'} | {start} |")
    for r in runs[1:]:
        v = r["vs_vm"]
        print(f"{r['run']}: same output as the VM on {v['same_output']}/{r['n']} images; right only on the phone: "
              f"{v['right_on_phone_only']}, only on the VM: {v['right_on_vm_only']} (McNemar p = {v['mcnemar_p']:.2f})")
    for r in runs:
        r.pop("_preds"), r.pop("_right")
    out = a.phone[0] / "comparison.json"
    out.write_text(json.dumps({"bundle": bundle, "runs": runs}, indent=1) + "\n")
    print("written", out)


if __name__ == "__main__":
    main()
