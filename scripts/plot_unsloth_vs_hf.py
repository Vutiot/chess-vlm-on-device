"""Unsloth vs plain Hugging Face (transformers+PEFT+TRL) on the 10k Kaggle run: val loss vs wall time + summary table."""
import json, re, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
R = Path(__file__).resolve().parents[1]; OUT = R / "logs/plots_10k"; OUT.mkdir(parents=True, exist_ok=True)
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
plt.rcParams.update({"font.size": 11, "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False})
# (panel, label, run dir, log, color, linestyle)
RUNS = [
    ("SmolVLM-256M", "Unsloth LoRA 16-bit", "outputs/smolvlm-256m-fen_20261120-1351", "logs/run10k_eval_smolvlm_256m.log", "#eb6834", "-"),
    ("SmolVLM-256M", "HF LoRA 16-bit", "outputs/smolvlm-256m-fen-hf_20261120-2235", "logs/hf_lora_smolvlm_256m_clean.log", "#2a78d6", "-"),
    ("SmolVLM-256M", "HF full fine-tune (sans PEFT)", "outputs/smolvlm-256m-fen-hf-full_20261120-2146", "logs/hf_full_smolvlm_256m.log", "#1baf7a", "--"),
    ("Gemma 4 E2B QAT", "Unsloth QLoRA 4-bit", "outputs/gemma4-e2b-qat-fen_20261120-1742", "logs/run10k_eval_gemma4_e2b_qat.log", "#eb6834", "-"),
    ("Gemma 4 E2B QAT", "HF QLoRA 4-bit", "outputs/gemma4-e2b-qat-fen-hf_20261121-0053", "logs/hf_qlora_gemma4_e2b.log", "#2a78d6", "-"),
    ("Gemma 4 E2B QAT", "HF non quantisé, vision + 6 couches", "outputs/gemma4-e2b-qat-fen-hf6_20261121-0714", "logs/hf_partial6_gemma4_e2b_qat.log", "#1baf7a", "--"),
]
# This run crashed on its final save (disk full) and was resumed from step 500: its log only holds the
# resumed part, so use the wall time of the first pass through step 625 (5 h 19 min 40 s).
RUNTIME_OVERRIDE = {"HF non quantisé, vision + 6 couches": 19180.0}
rows = []
fig, axes = plt.subplots(1, 2, figsize=(12.5, 5), dpi=150)
for ax, panel in zip(axes, ["SmolVLM-256M", "Gemma 4 E2B QAT"]):
    for p, lab, d, log, c, ls in [r for r in RUNS if r[0] == panel]:
        st = R / d / "checkpoint-625/trainer_state.json"
        if not st.exists(): continue
        h = json.load(open(st))["log_history"]; txt = open(R / log).read()
        rt = float(re.search(r"'train_runtime': '([0-9.e+]+)'", txt).group(1))
        rt = RUNTIME_OVERRIDE.get(lab, rt)
        val = eval(re.search(r"^val (\{.*\})", txt, re.M).group(1))
        peak = re.search(r"peak_mem_GB ([0-9.]+)", txt)
        if not peak and "Unsloth" in lab:  # measured afterwards on 30-step runs (scripts/queue_vram_unsloth.sh)
            vl = R / ("logs/vram_unsloth_" + ("smolvlm_256m" if "Smol" in panel else "gemma4_e2b_qat") + ".log")
            peak = re.search(r"peak_mem_GB ([0-9.]+)", open(vl).read())
        ev = [(e["step"], e["eval_loss"]) for e in h if "eval_loss" in e]
        # wall time per eval point: HF runs log wall_s; Unsloth runs -> linear in step (runtime/625)
        ws = {e["step"]: float(e["wall_s"]) for e in h if "wall_s" in e}
        t = [ws.get(s, s * rt / 625) / 60 for s, _ in ev]
        ax.plot(t, [l for _, l in ev], color=c, lw=2, ls=ls, marker="o", ms=4, label=f"{lab} ({rt/60:.0f} min)")
        rows.append({"modele": panel, "methode": lab, "temps_min": round(rt / 60), "s_par_step": round(rt / 625, 2),
                     "vram_max_GB": float(peak.group(1)) if peak else None, "loss_val_finale": round(ev[-1][1], 5),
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
