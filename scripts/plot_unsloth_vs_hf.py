"""Unsloth vs plain Hugging Face (transformers+PEFT+TRL) on the 10k Kaggle run: val loss vs wall time + summary table.
Reads results/ only (see extract_run_metrics.py), no logs or checkpoints needed."""
import json, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
R = Path(__file__).resolve().parents[1]; OUT = R / "results/plots"; OUT.mkdir(parents=True, exist_ok=True)
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
plt.rcParams.update({"font.size": 11, "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False})
# (panel, label, run, color, linestyle)
RUNS = [
    ("SmolVLM-256M", "Unsloth LoRA 16-bit", "smolvlm-256m-fen_20261120-1351", "#eb6834", "-"),
    ("SmolVLM-256M", "HF LoRA 16-bit", "smolvlm-256m-fen-hf_20261120-2235", "#2a78d6", "-"),
    ("SmolVLM-256M", "HF full fine-tune (sans PEFT)", "smolvlm-256m-fen-hf-full_20261120-2146", "#1baf7a", "--"),
    ("Gemma 4 E2B QAT", "Unsloth QLoRA 4-bit", "gemma4-e2b-qat-fen_20261120-1742", "#eb6834", "-"),
    ("Gemma 4 E2B QAT", "HF QLoRA 4-bit", "gemma4-e2b-qat-fen-hf_20261121-0053", "#2a78d6", "-"),
    ("Gemma 4 E2B QAT", "HF non quantisé, vision + 6 couches", "gemma4-e2b-qat-fen-hf6_20261121-0714", "#1baf7a", "--"),
]
TRAINING = json.load(open(R / "results/run_metrics.json"))["training"]
rows = []
fig, axes = plt.subplots(1, 2, figsize=(12.5, 5), dpi=150)
for ax, panel in zip(axes, ["SmolVLM-256M", "Gemma 4 E2B QAT"]):
    for p, lab, d, c, ls in [r for r in RUNS if r[0] == panel]:
        h = json.load(open(R / "results/runs" / d / "log_history.json"))
        val = json.load(open(R / "results/runs" / d / "val_metrics.json"))
        rt, peak = TRAINING[d]["train_runtime_s"], TRAINING[d]["peak_mem_GB"]
        ev = [(e["step"], e["eval_loss"]) for e in h if "eval_loss" in e]
        # wall time per eval point: HF runs log wall_s; Unsloth runs -> linear in step (runtime/625)
        ws = {e["step"]: float(e["wall_s"]) for e in h if "wall_s" in e}
        t = [ws.get(s, s * rt / 625) / 60 for s, _ in ev]
        ax.plot(t, [l for _, l in ev], color=c, lw=2, ls=ls, marker="o", ms=4, label=f"{lab} ({rt/60:.0f} min)")
        rows.append({"modele": panel, "methode": lab, "temps_min": round(rt / 60), "s_par_step": round(rt / 625, 2),
                     "vram_max_GB": peak, "loss_val_finale": round(ev[-1][1], 5),
                     "val_exact_%": round(100 * val["exact"], 1), "val_cases_%": round(100 * val["squares"], 2)})
    ax.set_yscale("log"); ax.grid(True, color=GRID, lw=0.8); ax.set_axisbelow(True)
    ax.set_xlabel("Temps d'entraînement (min, évals comprises)"); ax.set_title(panel, loc="left", color=INK, fontsize=12)
    ax.legend(frameon=False, fontsize=9, loc="upper right")
axes[0].set_ylabel("Loss val (200 images, échelle log)")
fig.suptitle("Image2FEN, 10k Kaggle : Unsloth vs Hugging Face (transformers + PEFT + TRL), Quadro RTX 5000",
             x=0.01, ha="left", color=INK, fontsize=13)
fig.text(0.01, 0.01, "Axe du temps : position de chaque éval estimée au prorata des steps (temps total / 625). "
         "Gemma non quantisé : seuls la vision et les 6 dernières couches sont entraînées, le modèle entier ne tient pas sur 16 Go.",
         fontsize=8, color=INK2)
fig.tight_layout(rect=(0, 0.035, 1, 1)); fig.savefig(OUT / "unsloth_vs_hf_10k_kaggle.png")
json.dump(rows, open(OUT / "unsloth_vs_hf_10k_kaggle.json", "w"), indent=1, ensure_ascii=False)
for r in rows: print(r)
