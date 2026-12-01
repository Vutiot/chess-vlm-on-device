"""Evaluate a model, or saved predictions, on a dataset declared in YAML.

  python -m image2fen.eval --backend predictions --dataset configs/datasets/kaggle_test.yaml \\
      --predictions outputs/<run>/lora/test_preds.jsonl --out-dir outputs/eval/<name>
  python -m image2fen.eval --backend hf --dataset ... --model outputs/<run>/lora --config configs/<model>.yaml ...
  python -m image2fen.eval --backend gguf --dataset ... --model m.gguf --mmproj p.gguf --config ... --template ...

Writes report.json and report.md (and predictions.jsonl for hf and gguf) to --out-dir.
The hf and gguf backends have not been run with a real model yet.
"""
from __future__ import annotations

import argparse
import json
import shlex
import sys
from pathlib import Path

import yaml

from .datasets import check_alignment, load_dataset, load_predictions
from .metrics import compute_report, render_markdown


def run_hf(a: argparse.Namespace, rows: list[dict], cfg: dict, log: Path) -> None:
    from ..infer import evaluate, load_for_eval  # needs torch and Unsloth

    from ..data import FenSFTDataset

    model, processor = load_for_eval(a.model, cfg, a.load_in_4bit)
    evaluate(model, processor, FenSFTDataset(rows, image_size=cfg["image_size"]), log_path=log)


def run_gguf(a: argparse.Namespace, rows: list[dict], cfg: dict, log: Path) -> None:
    from ..data import FenSFTDataset
    from ..fen import score
    from ..gguf import predict_gguf

    ds = FenSFTDataset(rows, image_size=cfg["image_size"])
    with open(log, "w") as f:
        for i in range(len(ds)):
            r = predict_gguf(ds, i, cli=a.cli, model=a.model, mmproj=a.mmproj, threads=a.threads,
                             template=a.template, extra=shlex.split(a.extra))
            f.write(json.dumps({**r, **score(r["pred"], r["target"])}) + "\n")
            f.flush()
            print(f"{i + 1}/{len(ds)}", "TRUNCATED" if r["truncated"] else "", file=sys.stderr)


def main(argv: list[str] | None = None) -> dict:
    from ..gguf import DEFAULT_CLI

    ap = argparse.ArgumentParser(prog="python -m image2fen.eval", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--backend", choices=["hf", "gguf", "predictions"], required=True)
    ap.add_argument("--dataset", type=Path, required=True, help="yaml, see configs/datasets/")
    ap.add_argument("--n", type=int, help="first n images (default: n in the dataset yaml)")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--predictions", type=Path, help="predictions: saved .jsonl file")
    ap.add_argument("--model", help="hf: Hub id or LoRA directory. gguf: text model")
    ap.add_argument("--config", type=Path, help="hf, gguf: training yaml (image settings)")
    ap.add_argument("--load-in-4bit", action="store_true", help="hf")
    ap.add_argument("--mmproj", help="gguf")
    ap.add_argument("--template", type=Path, help="gguf: jinja chat template")
    ap.add_argument("--extra", default="", help="gguf: extra llama-mtmd-cli arguments")
    ap.add_argument("--threads", default="2", help="gguf")
    ap.add_argument("--cli", type=Path, default=DEFAULT_CLI, help="gguf: llama-mtmd-cli")
    a = ap.parse_args(argv)
    needed = {"hf": ["model", "config"], "gguf": ["model", "mmproj", "config"], "predictions": ["predictions"]}
    missing = [f"--{k}" for k in needed[a.backend] if not getattr(a, k)]
    if missing:
        ap.error(f"--backend {a.backend} needs {', '.join(missing)}")

    # Predictions set n: a file often covers only the first images of a dataset.
    preds = load_predictions(a.predictions) if a.backend == "predictions" else None
    dataset, rows = load_dataset(a.dataset, a.n or (len(preds) if preds else None))
    a.out_dir.mkdir(parents=True, exist_ok=True)
    if preds is None:
        log = a.out_dir / "predictions.jsonl"
        cfg = yaml.safe_load(a.config.read_text())
        (run_hf if a.backend == "hf" else run_gguf)(a, rows, cfg, log)
        preds = load_predictions(log)
    check_alignment(preds, rows)
    report = {"dataset": dataset["name"], "backend": a.backend,
              "source": str(a.predictions or a.model), **compute_report(preds)}
    (a.out_dir / "report.json").write_text(json.dumps(report, indent=1) + "\n")
    md = render_markdown(report, f"{dataset['name']}: {report['source']}")
    (a.out_dir / "report.md").write_text(md)
    print(md)
    return report


if __name__ == "__main__":
    main()
