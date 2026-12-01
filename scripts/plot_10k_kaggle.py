"""Plots for the 10k Kaggle runs: training loss per step + final metrics (train200/val500/test1000).
Reads results/ only (see extract_run_metrics.py), no logs or checkpoints needed."""
import json, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

R = Path(__file__).resolve().parents[1]
OUT = R / "results/plots"; OUT.mkdir(parents=True, exist_ok=True)
RUNS = {
    "Gemma 4 E2B (QLoRA 4-bit, 1 h 42)": ("gemma4-e2b-fen_20261109-0759", "#2a78d6"),
    "SmolVLM-256M (LoRA 16-bit, 40 min)": ("smolvlm-256m-fen_20261109-0943", "#eb6834"),
}
SCORES = json.load(open(R / "results/run_metrics.json"))["scores"]
METRICS = {}  # label -> metric -> [train, val, test] in %
for label, (run, _) in RUNS.items():
    val = json.load(open(R / "results/runs" / run / "val_metrics.json"))
    by_split = [SCORES[run]["train"], val, SCORES[run]["test"]]
    METRICS[label] = {k: [100 * m[k] for m in by_split] for k in ("exact", "squares")}
SPLITS = ["Train\n(200 vues)", "Val\n(500)", "Test\n(1 000)"]
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
plt.rcParams.update({"font.size": 11, "axes.edgecolor": GRID, "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False,
                     "axes.spines.right": False, "figure.facecolor": "white"})

# 1) loss train / eval (re-run of 2026-11-20 with val loss every 25 steps on 200 val images)
EVAL_RUNS = {
    "Gemma 4 E2B": ("gemma4-e2b-fen_20261120-1447", "#2a78d6"),
    "SmolVLM-256M": ("smolvlm-256m-fen_20261120-1351", "#eb6834"),
}
fig, axes = plt.subplots(1, 2, figsize=(12, 5), dpi=150, sharey=True)
for ax, (name, (d, c)) in zip(axes, EVAL_RUNS.items()):
    h = json.load(open(R / "results/runs" / d / "log_history.json"))
    tr = [(e["step"], e["loss"]) for e in h if "loss" in e]
    ev = [(e["step"], e["eval_loss"]) for e in h if "eval_loss" in e]
    ax.plot(*zip(*tr), color=c, lw=2, alpha=0.45, label="train (batch augmenté, tous les 10 steps)")
    ax.plot(*zip(*ev), color=c, lw=2, ls="--", marker="o", ms=5, mec="white", mew=1,
            label="eval (200 images val, toutes les 25 steps)")
    ax.annotate(f"{ev[-1][1]:.4f}", ev[-1], xytext=(6, 0), textcoords="offset points", color=INK2, fontsize=9, va="center")
    ax.set_yscale("log"); ax.grid(True, which="major", color=GRID, lw=0.8); ax.set_axisbelow(True)
    ax.set_xlim(-10, 680); ax.set_xlabel("Step (batch 16, 625 steps = 1 epoch de 10 000 images)")
    ax.set_title(name, loc="left", color=INK, fontsize=12); ax.legend(frameon=False, loc="upper right", fontsize=9)
axes[0].set_ylabel("Loss (échelle log)")
fig.suptitle("Image2FEN, run 10k Kaggle : loss train / eval par step", x=0.01, ha="left", color=INK, fontsize=13)
fig.tight_layout(); fig.savefig(OUT / "loss_train_eval_10k_kaggle.png")

# 2) final metrics (dot plot, zoomed axis -> dots not bars)
fig, axes = plt.subplots(1, 2, figsize=(11, 5), dpi=150, sharey=True)
for ax, key, title in zip(axes, ["exact", "squares"], ["Exact-match FEN (%)", "Cases justes (%)"]):
    for i, (name, (_, c)) in enumerate(RUNS.items()):
        off = -0.18 if i == 0 else 0.18
        xs = [k + off for k in range(3)]; ys = METRICS[name][key]
        ax.scatter(xs, ys, s=90, color=c, edgecolor="white", linewidth=2, zorder=3, label=name)
        for x, y in zip(xs, ys):
            ax.annotate(f"{y:.1f}" if key == "exact" else f"{y:.2f}", (x, y), xytext=(0, 9),
                        textcoords="offset points", ha="center", fontsize=9, color=INK2)
    ax.axhline(95, color=INK2, lw=1, ls="--"); ax.text(2.45, 95.1, "seuil 95 %", ha="right", fontsize=9, color=INK2)
    ax.set_xticks(range(3)); ax.set_xticklabels(SPLITS); ax.set_xlim(-0.5, 2.5); ax.set_ylim(94.5, 100.6)
    ax.grid(True, axis="y", color=GRID, lw=0.8); ax.set_axisbelow(True)
    ax.set_title(title, loc="left", color=INK, fontsize=12)
axes[0].legend(frameon=False, loc="lower left", bbox_to_anchor=(0, 0.1), fontsize=9)
fig.suptitle("Image2FEN, run 10k Kaggle : métriques finales (checkpoint 625)", x=0.01, ha="left", color=INK, fontsize=13)
fig.text(0.01, 0.01, "Axe zoomé 94,5-100 %. Une FEN invalide compte 0 case juste : SmolVLM produit 2 FEN invalides sur 500 en val (99,6 % valides), d'où 99,60 % de cases.",
         fontsize=8, color=INK2)
fig.tight_layout(rect=(0, 0.03, 1, 0.95)); fig.savefig(OUT / "metrics_10k_kaggle.png")
print("ok", OUT)
