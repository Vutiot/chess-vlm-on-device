"""Metrics, confidence intervals and report. Standard library only."""
from __future__ import annotations

import math
import random

from ..fen import board_to_grid, extract_board, score
from ..validate import validate

LABELS = list(".PNBRQKpnbrqk")  # "." = empty square


def wilson(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    """95% Wilson score interval for k successes out of n."""
    if n == 0:
        raise ValueError("no sample")
    p, d = k / n, 1 + z * z / n
    centre = (p + z * z / (2 * n)) / d
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    # The bound is exactly 0 (or 1) at k = 0 (or n): avoid the floating point error.
    return (0.0 if k == 0 else centre - half), (1.0 if k == n else centre + half)


def bootstrap_mean(values: list[float], resamples: int = 2000, seed: int = 0) -> tuple[float, float]:
    """95% percentile bootstrap interval of the mean, resampling images (the squares of one board are
    not independent). If all values are equal the interval has no width: it says nothing then."""
    if not values:
        raise ValueError("no sample")
    rng, n = random.Random(seed), len(values)
    means = sorted(sum(rng.choices(values, k=n)) / n for _ in range(resamples))
    return means[int(0.025 * resamples)], means[min(resamples - 1, int(0.975 * resamples))]


def compute_report(rows: list[dict], resamples: int = 2000, seed: int = 0) -> dict:
    """rows: {"pred": model output or FEN, "target": FEN}."""
    n = len(rows)
    scores = [score(r["pred"], r["target"]) for r in rows]
    exact = sum(s["exact"] == 1 for s in scores)
    valid = sum(s["valid"] == 1 for s in scores)
    squares = [s["squares"] for s in scores]
    confusion = {t: dict.fromkeys(LABELS, 0) for t in LABELS}  # confusion[target][predicted]
    occupied_target = occupied_pred = occupied_right = 0
    for r in rows:
        target, pred = board_to_grid(r["target"]), board_to_grid(extract_board(r["pred"]))
        occupied_target += sum(t != "." for row in target for t in row)
        if pred is None:
            continue  # no readable square: counts as missed in recall, not in precision or confusion
        for t, p in ((t, p) for tr, pr in zip(target, pred) for t, p in zip(tr, pr)):
            confusion[t][p] += 1
            occupied_pred += p != "."
            occupied_right += p != "." and p == t
    checks = [validate(r["pred"]).valid for r in rows]
    accepted = sum(checks)
    accepted_right = sum(c and s["exact"] == 1 for c, s in zip(checks, scores))
    return {
        "n": n,
        "exact": {"value": exact / n, "count": exact, "ci95_wilson": wilson(exact, n)},
        "squares": {"value": sum(squares) / n, "ci95_bootstrap": bootstrap_mean(squares, resamples, seed),
                    "resamples": resamples, "seed": seed},
        "valid": {"value": valid / n, "count": valid},
        "occupied_squares": {
            "precision": occupied_right / occupied_pred if occupied_pred else None,
            "recall": occupied_right / occupied_target if occupied_target else None,
            "right": occupied_right, "predicted": occupied_pred, "target": occupied_target,
        },
        "abstention": {"coverage": accepted / n,
                       "precision": accepted_right / accepted if accepted else None},
        "confusion": {"labels": LABELS, "boards": valid, "rows_target_columns_predicted":
                      [[confusion[t][p] for p in LABELS] for t in LABELS]},
    }


def _pct(x: float | None, digits: int = 2) -> str:
    return "n/a" if x is None else f"{100 * x:.{digits}f} %"


def render_markdown(report: dict, title: str) -> str:
    e, s, o, a, c = (report[k] for k in ("exact", "squares", "occupied_squares", "abstention", "confusion"))
    lines = [
        f"# {title}", "",
        "| Metric | Value | 95 % CI |", "|---|---|---|",
        f"| n | {report['n']} | |",
        f"| Exact | {_pct(e['value'])} ({e['count']}) | {_pct(e['ci95_wilson'][0])} to {_pct(e['ci95_wilson'][1])} (Wilson) |",
        f"| Squares (0 if invalid) | {_pct(s['value'])} | {_pct(s['ci95_bootstrap'][0])} to {_pct(s['ci95_bootstrap'][1])} (bootstrap over images) |",
        f"| Valid FEN | {_pct(report['valid']['value'])} ({report['valid']['count']}) | |",
        f"| Occupied squares, precision | {_pct(o['precision'])} | |",
        f"| Occupied squares, recall | {_pct(o['recall'])} | |",
        f"| Abstention, coverage | {_pct(a['coverage'])} | |",
        f"| Abstention, precision of accepted answers | {_pct(a['precision'])} | |", "",
        "Occupied squares: a wrong piece counts against both. An unreadable board has no prediction, so "
        "it lowers recall only.", "",
        f"## Confusion matrix ({c['boards']} valid boards)", "",
        "Rows: target. Columns: prediction. `.` is an empty square.", "",
        "| |" + "|".join(f" `{x}` " for x in c["labels"]) + "|", "|---|" + "---|" * len(c["labels"]),
    ]
    for label, row in zip(c["labels"], c["rows_target_columns_predicted"]):
        lines.append(f"| `{label}` |" + "|".join(f" {v} " for v in row) + "|")
    return "\n".join(lines) + "\n"
