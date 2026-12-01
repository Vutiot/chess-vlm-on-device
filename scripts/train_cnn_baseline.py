"""Train and evaluate the 64-square CNN baseline.

  python scripts/train_cnn_baseline.py --out-dir outputs/cnn_baseline --report-dir results/eval

Trains on the first --limit images of the Kaggle train split: 10,000 by default, the same images as the
VLMs. The number of epochs is fixed and the last one is kept. Kaggle val is only printed, and the test
sets are read once, at the end. Reports come from image2fen.eval (Kaggle test, paulprt test, ood15).
Also measures the file size and the CPU time per image. The last one covers decoding, resizing and the
model, but not the start of Python, so it cannot be compared with llama-mtmd-cli, which reloads its
model for each image.
"""
import argparse
import json
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import torch  # noqa: E402
from torch import nn  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402

from image2fen.cnn import SquareCNN, SquareDataset, predict_board  # noqa: E402
from image2fen.data import read_manifest  # noqa: E402
from image2fen.eval import load_dataset  # noqa: E402
from image2fen.eval.__main__ import main as run_eval  # noqa: E402

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--data-dir", type=Path, default=Path.home() / "data/image2fen")
ap.add_argument("--out-dir", type=Path, required=True, help="model.pt and metrics.json, must not have a model yet")
ap.add_argument("--report-dir", type=Path, required=True, help="one cnn_<dataset>/ folder per test set")
ap.add_argument("--datasets", nargs="+", default=["kaggle_test", "paulprt_test", "ood15"])
ap.add_argument("--eval-n", type=int, help="first n images of each test set (smoke test)")
ap.add_argument("--limit", type=int, default=10000)
ap.add_argument("--val-n", type=int, default=500)
ap.add_argument("--epochs", type=int, default=5, help="0: evaluate the untrained model (smoke test)")
ap.add_argument("--batch-size", type=int, default=16, help="boards (64 squares each)")
ap.add_argument("--lr", type=float, default=1e-3)
ap.add_argument("--augment-p", type=float, default=0.5)
ap.add_argument("--width", type=int, default=32)
ap.add_argument("--workers", type=int, default=3)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--cpu-threads", type=int, default=2, help="threads used to measure the CPU time")
ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
a = ap.parse_args()
if (a.out_dir / "model.pt").exists():
    sys.exit(f"{a.out_dir / 'model.pt'} already exists: choose another --out-dir")
a.out_dir.mkdir(parents=True, exist_ok=True)


def exact_rate(model: SquareCNN, rows: list[dict]) -> float:
    """Share of boards read exactly (the targets of the datasets are normalised)."""
    model.eval()
    ds = SquareDataset(rows)
    return sum(predict_board(model, ds.load_image(i, train=False)) == r["fen"] for i, r in enumerate(rows)) / len(rows)


torch.manual_seed(a.seed)
train_rows = read_manifest(a.data_dir / "train.jsonl", a.limit)
val_rows = read_manifest(a.data_dir / "val.jsonl", a.val_n)
model = SquareCNN(a.width).to(a.device)
loader = DataLoader(SquareDataset(train_rows, a.augment_p, a.seed), batch_size=a.batch_size, shuffle=True,
                    num_workers=a.workers)
optimizer = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, a.lr, total_steps=a.epochs * len(loader)) if a.epochs else None
# Most squares are empty: give the pieces more weight, as a fixed choice (not tuned).
weights = torch.ones(13, device=a.device)
weights[0] = 0.25
loss_fn = nn.CrossEntropyLoss(weight=weights)
history, start = [], time.time()
for epoch in range(a.epochs):
    model.train()
    total = 0.0
    for squares, labels in loader:
        loss = loss_fn(model(squares.flatten(0, 1).to(a.device)), labels.flatten().to(a.device))
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        scheduler.step()
        total += loss.item()
    history.append({"epoch": epoch + 1, "loss": total / len(loader), "val_exact": exact_rate(model, val_rows),
                    "seconds": round(time.time() - start, 1)})
    print(history[-1], flush=True)

model.eval()
torch.save({"width": a.width, "state_dict": {k: v.cpu() for k, v in model.state_dict().items()}}, a.out_dir / "model.pt")

for name in a.datasets:
    config = ROOT / f"configs/datasets/{name}.yaml"
    _, rows = load_dataset(config, a.eval_n)
    preds, ds = a.out_dir / f"{name}_preds.jsonl", SquareDataset(rows)
    with open(preds, "w") as f:
        for i, r in enumerate(rows):
            pred = predict_board(model, ds.load_image(i, train=False))
            f.write(json.dumps({"image": r["image"], "target": r["fen"], "pred": pred}) + "\n")
    run_eval(["--backend", "predictions", "--dataset", str(config), "--predictions", str(preds),
              "--out-dir", str(a.report_dir / f"cnn_{name}")])

model.to("cpu")
torch.set_num_threads(a.cpu_threads)
timing, times = SquareDataset(val_rows[:100]), []
predict_board(model, timing.load_image(0, train=False))  # warm-up
for i in range(len(timing)):
    t = time.perf_counter()
    predict_board(model, timing.load_image(i, train=False))
    times.append(time.perf_counter() - t)
metrics = {
    "train_images": len(train_rows), "epochs": a.epochs, "width": a.width, "seed": a.seed,
    "device": a.device, "history": history,
    "parameters": sum(p.numel() for p in model.parameters()),
    "model_MB": (a.out_dir / "model.pt").stat().st_size / 1e6,  # float32, 1 MB = 10^6 bytes
    "cpu_ms_per_image_median": 1000 * statistics.median(times), "cpu_images_timed": len(times),
    "cpu_threads": a.cpu_threads,
}
(a.out_dir / "metrics.json").write_text(json.dumps(metrics, indent=1) + "\n")
a.report_dir.mkdir(parents=True, exist_ok=True)
(a.report_dir / "cnn_metrics.json").write_text(json.dumps(metrics, indent=1) + "\n")
print(json.dumps(metrics))
