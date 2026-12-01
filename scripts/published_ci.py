"""Recompute every published score, with 95% intervals, from the saved predictions (CPU only).

Reads configs/published.yaml, checks the predictions against their dataset, writes
results/published_ci.json and prints a table. A score that does not match the published one, at the
precision it was published with, is reported, not corrected.
"""
import json
import sys
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import yaml  # noqa: E402

from image2fen.eval import check_alignment, compute_report, load_dataset, load_predictions  # noqa: E402


def matches(value: float, published, text: str) -> bool:
    """True if value (0 to 1) rounds to the published percentage, at its number of decimals."""
    if published is None:
        return True
    digits = len(text.split(".")[1]) if "." in text else 0
    step = Decimal(1).scaleb(-digits)
    # 10 digits first, so that float noise does not change the rounding.
    exact = Decimal(str(round(100 * value, 10)))
    return exact.quantize(step, ROUND_HALF_UP) == Decimal(text).quantize(step)


# BaseLoader keeps the published numbers as text, with their decimals ("99.80").
text = (ROOT / "configs/published.yaml").read_text()
entries, raw = yaml.safe_load(text), yaml.load(text, Loader=yaml.BaseLoader)
out, mismatches = {}, []
for e, r in zip(entries, raw):
    preds = load_predictions(ROOT / e["predictions"])
    if len(preds) != e["n"]:
        sys.exit(f"{e['id']}: {len(preds)} predictions, {e['n']} published")
    check_alignment(preds, load_dataset(ROOT / f"configs/datasets/{e['dataset']}.yaml", e["n"])[1])
    rep = compute_report(preds)
    for key in ("exact", "squares"):
        if not matches(rep[key]["value"], e[key], r[key]):
            mismatches.append(f"{e['id']} {key}: published {r[key]}, recomputed {100 * rep[key]['value']:.3f}")
    out[e["id"]] = {"dataset": e["dataset"], "predictions": e["predictions"], **rep}
    p = lambda x: "n/a" if x is None else f"{100 * x:.2f}"  # noqa: E731
    ex, sq, oc = rep["exact"], rep["squares"], rep["occupied_squares"]
    print(f"{e['id']:26} n={e['n']:4} exact={p(ex['value'])} [{p(ex['ci95_wilson'][0])}, {p(ex['ci95_wilson'][1])}] "
          f"squares={p(sq['value'])} [{p(sq['ci95_bootstrap'][0])}, {p(sq['ci95_bootstrap'][1])}] "
          f"occ P={p(oc['precision'])} R={p(oc['recall'])}")
lines = [f" {json.dumps(k)}: {json.dumps(v)}" for k, v in out.items()]
(ROOT / "results/published_ci.json").write_text("{\n" + ",\n".join(lines) + "\n}\n")
print(f"{len(out)} scores, {len(mismatches)} mismatch(es)")
print("\n".join(mismatches))
