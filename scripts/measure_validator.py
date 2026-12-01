"""Measure validate() on the predictions behind the published scores (configs/published.yaml, CPU only).

An accepted answer passes validate(). Precision = exact share of the accepted answers. Coverage = share
of accepted answers. Also counts the real boards (targets) that validate() would reject.
"""
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import yaml  # noqa: E402

from image2fen.fen import score  # noqa: E402
from image2fen.validate import validate  # noqa: E402


def measure(rows: list[dict]) -> dict:
    n = len(rows)
    ok = [score(r["pred"], r["target"])["exact"] == 1 for r in rows]
    checks = [validate(r["pred"]) for r in rows]
    accepted = sum(c.valid for c in checks)
    errors, caught = n - sum(ok), sum(not o and not c.valid for o, c in zip(ok, checks))
    right_accepted = sum(o and c.valid for o, c in zip(ok, checks))
    return {
        "n": n, "errors": errors, "errors_caught": caught,
        "errors_malformed": sum(c.reason == "malformed" for c in checks),
        "right_rejected": sum(ok) - right_accepted,
        "targets_rejected": sum(not validate(r["target"]).valid for r in rows),
        "coverage": accepted / n,
        "accuracy_without_abstention": sum(ok) / n,
        "precision_when_accepted": right_accepted / accepted if accepted else None,
        "reasons": dict(Counter(c.reason for c in checks if not c.valid).most_common()),
    }


def main() -> None:
    entries, groups = yaml.safe_load((ROOT / "configs/published.yaml").read_text()), {}
    res = {"runs": {}}
    for e in entries:
        rows = [json.loads(line) for line in open(ROOT / e["predictions"])]
        rows = [{"pred": r.get("raw", r["pred"]), "target": r.get("target") or r["fen"]} for r in rows]
        assert len(rows) == e["n"], (e["id"], len(rows))
        res["runs"][e["id"]] = measure(rows)
        for g in (f"section {e['section']}", "all"):
            groups.setdefault(g, []).extend(rows)
    res["groups"] = {g: measure(rows) for g, rows in groups.items()}
    out = ROOT / "results/validator.json"
    out.write_text(json.dumps(res, indent=1) + "\n")
    for name, m in {**res["runs"], **res["groups"]}.items():
        prec = m["precision_when_accepted"]
        print(f"{name:26} n={m['n']:5} errors={m['errors']:4} caught={m['errors_caught']:4} "
              f"right_rejected={m['right_rejected']:3} targets_rejected={m['targets_rejected']:3} "
              f"coverage={m['coverage']:.3f} acc={m['accuracy_without_abstention']:.4f} "
              f"precision={'-' if prec is None else format(prec, '.4f')} malformed={m['errors_malformed']}")
    print(res["groups"]["all"]["reasons"])


if __name__ == "__main__":
    main()
