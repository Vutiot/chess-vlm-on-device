"""Tests for image2fen.eval (no model, GPU or dataset)."""
import json
import math
from pathlib import Path

import pytest

yaml = pytest.importorskip("yaml")
pytest.importorskip("PIL")

from image2fen.eval import check_alignment, compute_report, load_dataset, load_predictions  # noqa: E402
from image2fen.eval.__main__ import main  # noqa: E402
from image2fen.eval.metrics import LABELS, bootstrap_mean, wilson  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
A = "8/8/4k3/8/2K5/8/3P4/8"
B = "8/8/4k3/8/2K5/8/3Q4/8"  # the pawn is read as a queen
EMPTY = "8/8/8/8/8/8/8/8"


@pytest.mark.parametrize("k, n, low, high", [
    (0, 50, 0.0, 0.0713), (50, 50, 0.9287, 1.0), (49, 50, 0.8950, 0.9965), (5, 10, 0.2366, 0.7634),
])
def test_wilson_matches_reference_values(k, n, low, high):
    lo, hi = wilson(k, n)
    assert (lo, hi) == (pytest.approx(low, abs=1e-4), pytest.approx(high, abs=1e-4))


def test_intervals_need_samples():
    for f in (lambda: wilson(0, 0), lambda: bootstrap_mean([])):
        with pytest.raises(ValueError):
            f()


def test_bootstrap_is_reproducible_and_contains_the_mean():
    values = [0.0] * 10 + [1.0] * 90
    lo, hi = bootstrap_mean(values)
    assert (lo, hi) == bootstrap_mean(values)
    assert lo < 0.9 < hi
    assert bootstrap_mean([1.0] * 5) == (1.0, 1.0)  # all equal: no width


def test_report_metrics():
    rows = [{"pred": A, "target": A}, {"pred": B, "target": A}, {"pred": "junk", "target": A}]
    r = compute_report(rows, resamples=50)
    assert r["n"] == 3 and r["exact"]["count"] == 1 and r["valid"]["count"] == 2
    assert r["squares"]["value"] == pytest.approx((1 + 63 / 64 + 0) / 3)
    o = r["occupied_squares"]
    # 3 pieces per board: 6 predicted on 2 valid boards, 5 right, 9 in the targets.
    assert (o["predicted"], o["right"], o["target"]) == (6, 5, 9)
    assert (o["precision"], o["recall"]) == (pytest.approx(5 / 6), pytest.approx(5 / 9))
    c = r["confusion"]["rows_target_columns_predicted"]
    assert c[LABELS.index("P")][LABELS.index("Q")] == 1
    assert sum(map(sum, c)) == 2 * 64  # the unreadable board is not in the matrix
    assert r["abstention"] == {"coverage": pytest.approx(2 / 3), "precision": 0.5}


def test_report_without_any_prediction():
    r = compute_report([{"pred": "", "target": EMPTY}], resamples=10)
    assert r["occupied_squares"]["precision"] is None and r["occupied_squares"]["recall"] is None
    assert r["abstention"]["precision"] is None
    assert not any(isinstance(v, float) and math.isnan(v) for v in r["squares"]["ci95_bootstrap"])


def write_jsonl(path, rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return path


def test_load_predictions_reads_both_formats(tmp_path):
    path = write_jsonl(tmp_path / "p.jsonl", [{"pred": A, "target": B, "raw": "x"}, {"pred": A, "fen": B}])
    assert load_predictions(path) == [{"pred": A, "target": B}] * 2


def test_alignment_is_checked():
    check_alignment([{"pred": B, "target": A}], [{"fen": A}])
    with pytest.raises(ValueError, match="prediction 0"):
        check_alignment([{"pred": A, "target": A}], [{"fen": B}])
    with pytest.raises(ValueError, match="1 predictions for 2"):
        check_alignment([{"pred": A, "target": A}], [{"fen": A}] * 2)


@pytest.fixture
def dataset(tmp_path):
    write_jsonl(tmp_path / "m.jsonl", [{"image": "a.png", "fen": A}, {"image": "b.png", "fen": B}])
    path = tmp_path / "d.yaml"
    path.write_text(f"name: test set\nmanifest: {tmp_path / 'm.jsonl'}\nn: 2\n")
    return path


def test_cli_on_saved_predictions(tmp_path, dataset):
    preds = write_jsonl(tmp_path / "p.jsonl", [{"pred": A, "target": A}, {"pred": A, "target": B}])
    args = ["--backend", "predictions", "--dataset", str(dataset), "--predictions", str(preds)]
    report = main([*args, "--out-dir", str(tmp_path / "out")])
    assert report["exact"]["value"] == 0.5 and report["dataset"] == "test set"
    saved = json.loads((tmp_path / "out/report.json").read_text())
    assert saved["exact"]["count"] == 1
    md = (tmp_path / "out/report.md").read_text()
    assert "Wilson" in md and "Confusion matrix (2 valid boards)" in md


def test_cli_checks_arguments_and_dataset_size(tmp_path, dataset):
    base = ["--dataset", str(dataset), "--out-dir", str(tmp_path / "out")]
    for backend in ("predictions", "hf", "gguf"):
        with pytest.raises(SystemExit):
            main(["--backend", backend, *base])
    with pytest.raises(ValueError, match="2 rows, 3 needed"):
        load_dataset(dataset, 3)


def test_an_empty_dataset_is_refused():
    # Ready for the photos (docs/annotation_guide.md), but empty for now.
    if len((ROOT / "data/ood_photos.csv").read_text().splitlines()) == 1:
        with pytest.raises(ValueError, match="is empty"):
            load_dataset(ROOT / "configs/datasets/ood_photos.yaml")


def test_repository_configs_are_consistent():
    names = {p.stem for p in (ROOT / "configs/datasets").glob("*.yaml")}
    published = yaml.safe_load((ROOT / "configs/published.yaml").read_text())
    assert {e["dataset"] for e in published} <= names
    assert len({e["id"] for e in published}) == len(published)
    cfg, rows = load_dataset(ROOT / "configs/datasets/ood15.yaml")
    assert len(rows) == cfg["n"] == 15 and all(Path(r["image"]).name in r["image"] for r in rows)
