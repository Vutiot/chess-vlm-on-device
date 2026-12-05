"""Graphs from the intermediate results kept in results/archive (no model weights needed).

  python scripts/plot_intermediate.py

Reads only small files: trainer_state.json of each checkpoint, *_preds.jsonl, eval logs
(results/archive, a copy of outputs/ and logs/ without weights). Writes in results/plots:
  a_loss_curves.png          train loss (smoothed) and eval loss of every run
  b_accuracy_by_checkpoint.png  exact-match by checkpoint (SmolVLM early stopping, Gemma paulprt)
  c_quant_tradeoff.png       val50 exact vs file size vs latency per GGUF, VM CPU and Pixel 8 Pro
  d_confusion_gemma0759.png  square-level confusion of Gemma 0759 (GGUF Q4_K_M imatrix val50, HF test)
and results/plots/intermediate_summary.json with the numbers behind the graphs.
GGUF file sizes are read from outputs/ when the files exist and cached in results/archive/gguf_sizes.json (local, gitignored),
so the graphs can be redrawn after the GGUF files are deleted.
"""
from __future__ import annotations

import glob
import json
import os
import re
import statistics as st
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402,F401
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from image2fen.fen import board_to_grid  # noqa: E402

A = ROOT / "results/archive"
OUT = ROOT / "results/plots"
SIZES = A / "gguf_sizes.json"
SUMMARY: dict = {}


def jl(path) -> list[dict]:
    return [json.loads(line) for line in open(path) if line.strip()]


def first_board(text: str) -> str:
    m = re.search(r"[pnbrqkPNBRQK1-8]+(?:/[pnbrqkPNBRQK1-8]+){7}", text or "")
    return m.group(0) if m else ""


def exact_rate(rows: list[dict]) -> float:
    if rows and "exact" in rows[0]:
        return float(np.mean([r["exact"] for r in rows]))
    return float(np.mean([first_board(r.get("raw", "")) == r["target"].split()[0] for r in rows]))


def smooth(y, k=5):
    y = np.asarray(y, float)
    if len(y) < k:
        return y
    return np.convolve(np.pad(y, (k // 2, k - 1 - k // 2), mode="edge"), np.ones(k) / k, mode="valid")


# ---------------------------------------------------------------- (a) loss curves
def last_state(run_dir: Path) -> dict | None:
    states = sorted(run_dir.glob("**/trainer_state.json"), key=lambda p: json.load(open(p)).get("global_step", 0))
    return json.load(open(states[-1])) if states else None


def plot_loss() -> None:
    runs = {}
    for d in sorted((A / "outputs").iterdir()):
        s = last_state(d)
        if s:
            runs[d.name] = s
    s = last_state(A / "logs/es_smolvlm_256m")
    if s and "smolvlm-256m-fen-paulprt_20261109-1426" not in runs:
        runs["smolvlm-256m-fen-paulprt_20261109-1426"] = s
    fig, axes = plt.subplots(2, 2, figsize=(14, 9), sharey="row")
    summary = {}
    for name, s in runs.items():
        h = s["log_history"]
        tr = [(e["step"], e["loss"]) for e in h if "loss" in e]
        ev = [(e["step"], e["eval_loss"]) for e in h if "eval_loss" in e]
        col = 0 if name.startswith("gemma") else 1
        row = 1 if "paulprt" in name else 0
        ax = axes[row][col]
        line, = ax.plot([x for x, _ in tr], smooth([y for _, y in tr]), lw=1.4, label=name)
        if ev:
            ax.plot([x for x, _ in ev], [y for _, y in ev], "--", color=line.get_color(), lw=1.2)
        summary[name] = {"steps": s.get("global_step"), "final_train_loss": tr[-1][1] if tr else None,
                         "final_eval_loss": ev[-1][1] if ev else None}
    titles = [["Gemma 4 E2B, Kaggle 10k", "SmolVLM-256M, Kaggle 10k"], ["Gemma 4 E2B, paulprt", "SmolVLM-256M, paulprt"]]
    for i in range(2):
        for j in range(2):
            ax = axes[i][j]
            ax.set_yscale("log")
            ax.set_title(titles[i][j])
            ax.set_xlabel("step")
            ax.grid(alpha=0.3, which="both")
            if ax.lines:
                ax.legend(fontsize=7)
    axes[0][0].set_ylabel("loss (log)")
    axes[1][0].set_ylabel("loss (log)")
    fig.suptitle("Training loss (solid, moving average over 5 logs) and eval loss (dashed)")
    fig.tight_layout()
    fig.savefig(OUT / "a_loss_curves.png", dpi=130)
    plt.close(fig)
    SUMMARY["a_loss"] = summary


# ---------------------------------------------------------------- (b) accuracy by checkpoint
def plot_by_checkpoint() -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    res = {}
    es = sorted(glob.glob(str(A / "logs/es_smolvlm_256m/checkpoint-*")), key=lambda p: int(p.rsplit("-", 1)[1]))
    for split, label in (("val", "val (n=200)"), ("real", "real photos (n=15)")):
        pts = [(int(p.rsplit("-", 1)[1]), exact_rate(jl(f"{p}/{split}_preds.jsonl")))
               for p in es if os.path.exists(f"{p}/{split}_preds.jsonl")]
        if pts:
            axes[0].plot(*zip(*pts), "o-", label=label)
            res[f"smolvlm_paulprt_es_{split}"] = pts
    axes[0].set_title("SmolVLM-256M, paulprt (early-stopping run)")
    g = A / "outputs/gemma4-e2b-fen-paulprt_20261109-1425"
    pts = []
    for p in sorted(g.glob("checkpoint-*")):
        if (p / "real_preds.jsonl").exists():
            pts.append((int(p.name.split("-")[1]), exact_rate(jl(p / "real_preds.jsonl"))))
    if (g / "lora/real_preds.jsonl").exists():
        st_ = last_state(g)
        pts.append((st_["global_step"] if st_ else 3509, exact_rate(jl(g / "lora/real_preds.jsonl"))))
    pts = sorted(set(pts))
    if pts:
        axes[1].plot(*zip(*pts), "o-", color="C2", label="real photos (n=15)")
        res["gemma_paulprt_real"] = pts
    axes[1].set_title("Gemma 4 E2B, paulprt")
    for ax in axes:
        ax.set_xlabel("checkpoint (step)")
        ax.set_ylabel("exact match")
        ax.set_ylim(-0.02, 1.02)
        ax.grid(alpha=0.3)
        ax.legend()
    fig.suptitle("Exact match by checkpoint (HF/Unsloth inference)")
    fig.tight_layout()
    fig.savefig(OUT / "b_accuracy_by_checkpoint.png", dpi=130)
    plt.close(fig)
    SUMMARY["b_checkpoints"] = res


# ---------------------------------------------------------------- (c) quantization trade-off
def gguf_sizes(paths: set[str]) -> dict:
    sizes = json.load(open(SIZES)) if SIZES.exists() else {}
    changed = False
    for p in paths:
        f = ROOT / p
        if p not in sizes and f.exists():
            sizes[p] = f.stat().st_size
            changed = True
    if changed:
        SIZES.write_text(json.dumps(sizes, indent=1, sort_keys=True) + "\n")
    return sizes


def label_of(model: str) -> tuple[str, str]:
    """(family, quant label) from a GGUF path."""
    name = Path(model).stem
    if "img70" in name:
        return "Gemma 4 E2B img70 (run 0259)", name.split("img70-")[1]
    if "0759" in name:
        return "Gemma 4 E2B (run 0759)", name.split("fen0759-")[1]
    if "gemma4-e2b-qat" in name:
        return "Gemma 4 E2B QAT (run 1742)", name.split("qat-fen-")[1]
    if "gemma4-e2b-fen" in name:
        return "Gemma 4 E2B (run 1447)", name.split("fen-")[1]
    if "fen512" in name:
        return "SmolVLM 512 px", name.split("fen512-")[1]
    return "SmolVLM 1024 px", name.split("fen-")[1]


def vm_points() -> list[dict]:
    """val50 results. The 4-thread re-measurement (lat4_*) replaces older runs of the same file.
    Models trained with a smaller image budget come from their own budget_* log (4 threads, same conditions)."""
    pts = {}
    old = sorted(glob.glob(str(A / "logs/gguf_*val50.log")))
    new = sorted(glob.glob(str(A / "logs/lat4_*val50.log"))) + sorted(glob.glob(str(A / "logs/budget_*img70_ple4_img70_val50.log")))
    for path in old + new:
        txt = open(path).read()
        m = re.findall(r"^RESULT (\{.*\})$", txt, re.M)
        if not m:
            continue
        r = json.loads(m[-1])
        onepass = "onepass" in Path(path).name
        fam, q = label_of(r["model"])
        if onepass:
            fam += " + one-pass patch"
        lat4 = Path(path).name.startswith(("lat4_", "budget_"))
        threads = 4 if lat4 or "gemma0759" in path else 2
        key = (fam, q)
        if key in pts and pts[key]["threads"] == 4 and not lat4:
            continue
        pts[key] = {"family": fam, "quant": q, "exact": r["exact"], "squares": r["squares"], "n": r["n"],
                    "sec_per_image": r["sec_per_image"], "threads": threads, "model": r["model"],
                    "mmproj": r["mmproj"], "source": Path(path).name}
    out = list(pts.values())
    sizes = gguf_sizes({p["model"] for p in out} | {p["mmproj"] for p in out})
    for p in out:
        p["size_gb"] = (sizes.get(p["model"], 0) + sizes.get(p["mmproj"], 0)) / 1e9 or None
    return out


def phone_points() -> list[dict]:
    out = []
    for b, bundle in (("SmolVLM 1024 px", "pixel_bundle"), ("SmolVLM 512 px", "pixel_bundle_512"),
                      ("Gemma 4 E2B 0759", "pixel_bundle_gemma_ple4")):
        info = json.load(open(A / f"outputs/{bundle}/bundle_info.json"))
        for d in sorted(glob.glob(str(A / f"outputs/{bundle}/results/phone/*"))):
            name = Path(d).name
            if "INVALID" in name or not os.path.exists(f"{d}/predictions.jsonl"):
                continue
            rows = jl(f"{d}/predictions.jsonl")
            if len(rows) < 50:
                continue
            ri = json.load(open(f"{d}/run_info.json")) if os.path.exists(f"{d}/run_info.json") else {}
            backend = "Vulkan GPU" if "vulkan" in name else "CPU"
            if "_k_" in name and "split" in name:  # phone_kernels.py run: Mali kernels, encoder GPU, LLM CPU
                backend = "Mali kernels, encoder GPU + LLM CPU"
            patch = " + one-pass" if "onepass" in name or (bundle == "pixel_bundle_512" and "_k_" in name) else ""
            q = max((k for k in info["models"] if k in name), key=len)
            mpath, ppath = f"outputs/{bundle}/{info['models'][q]}", f"outputs/{bundle}/{info['mmproj']}"
            sizes = gguf_sizes({mpath, ppath})
            msize, psize = sizes.get(mpath), sizes.get(ppath)
            w = sorted(r["wall_ms"] / 1000 for r in rows)
            out.append({"label": f"{b}{patch}, {q}, {backend}", "exact": exact_rate(rows), "n": len(rows),
                        "median_s": st.median(w), "p90_s": w[int(0.9 * len(w)) - 1],
                        "size_gb": (msize + psize) / 1e9 if msize and psize else None, "run": name,
                        "threads": ri.get("threads")})
    return out


def plot_quant() -> None:
    vm, ph = vm_points(), phone_points()
    fam_order = ["SmolVLM 1024 px", "SmolVLM 512 px", "SmolVLM 512 px + one-pass patch", "Gemma 4 E2B (run 1447)",
                 "Gemma 4 E2B QAT (run 1742)", "Gemma 4 E2B (run 0759)", "Gemma 4 E2B img70 (run 0259)"]
    qorder = ["q4_0", "q4_k_m", "q4_k_m-imat-ple4", "q4_k_m-imat", "q5_k_m-imat", "q6_k-imat", "q8_0", "bf16"]
    vm = sorted(vm, key=lambda p: (fam_order.index(p["family"]) if p["family"] in fam_order else 99,
                                   qorder.index(p["quant"]) if p["quant"] in qorder else 99))
    colors = {f: f"C{i}" for i, f in enumerate(fam_order)}
    fig = plt.figure(figsize=(17, 4 + 0.32 * (len(vm) + len(ph))))
    gs = fig.add_gridspec(2, 3, height_ratios=[len(vm), max(len(ph), 1) + 1.5], hspace=0.45, wspace=0.08)
    labels = [f"{p['family']}  {p['quant']}" for p in vm]
    y = np.arange(len(vm))[::-1]
    cols = [colors.get(p["family"], "grey") for p in vm]
    hatch = ["" if p["threads"] == 4 else "//" for p in vm]
    specs = [("exact", 100, "val50 exact match (%)", "{:.0f} %"), ("size_gb", 1, "GGUF size, LLM + mmproj (GB)", "{:.2f}"),
             ("sec_per_image", 1, "VM CPU, s per image (llama-mtmd-cli, reloads the model per image)", "{:.1f} s")]
    for j, (key, mul, title, fmt) in enumerate(specs):
        ax = fig.add_subplot(gs[0, j])
        vals = [(p[key] or 0) * mul for p in vm]
        bars = ax.barh(y, vals, color=cols, edgecolor="k", lw=0.4)
        for bar, h in zip(bars, hatch):
            bar.set_hatch(h)
        for yy, v in zip(y, vals):
            ax.text(v, yy, " " + fmt.format(v), va="center", fontsize=7)
        ax.set_yticks(y, labels if j == 0 else [""] * len(y), fontsize=7.5)
        ax.set_title(title, fontsize=9)
        ax.grid(alpha=0.3, axis="x")
        if key == "exact":
            ax.set_xlim(0, 112)
        else:
            ax.set_xlim(0, max(vals) * 1.18)
    fig.axes[2].text(1.0, -0.09, "hatched: older run with 2 threads (4 threads otherwise)", transform=fig.axes[2].transAxes,
                     ha="right", fontsize=7)
    if ph:
        yp = np.arange(len(ph))[::-1]
        plabels = [p["label"] + (f"  ({p['size_gb']:.2f} GB)" if p["size_gb"] else "") for p in ph]
        ax = fig.add_subplot(gs[1, 0])
        v = [p["exact"] * 100 for p in ph]
        ax.barh(yp, v, color="C7", edgecolor="k", lw=0.4)
        for yy, vv in zip(yp, v):
            ax.text(vv, yy, f" {vv:.0f} %", va="center", fontsize=7)
        ax.set_yticks(yp, plabels, fontsize=7.5)
        ax.set_xlim(0, 112)
        ax.set_title("Pixel 8 Pro: val50 exact match (%)", fontsize=9)
        ax.grid(alpha=0.3, axis="x")
        ax = fig.add_subplot(gs[1, 1:])
        med = [p["median_s"] for p in ph]
        ax.barh(yp, med, color="C7", edgecolor="k", lw=0.4,
                xerr=[[0] * len(ph), [p["p90_s"] - p["median_s"] for p in ph]], capsize=3)
        for yy, p in zip(yp, ph):
            ax.text(p["p90_s"], yy, f"  median {p['median_s']:.1f} s, p90 {p['p90_s']:.1f} s", va="center", fontsize=7)
        ax.set_yticks(yp, [""] * len(yp))
        ax.set_xlim(0, max(p["p90_s"] for p in ph) * 1.45)
        ax.set_title("Pixel 8 Pro: s per image (llama-server, 4 threads, USB to PC, throttled), bar = median, whisker = p90",
                     fontsize=9)
        ax.grid(alpha=0.3, axis="x")
    fig.suptitle("Quantization trade-off on the same 50 val images (VM CPU above, Pixel 8 Pro below)")
    fig.savefig(OUT / "c_quant_tradeoff.png", dpi=130, bbox_inches="tight")
    plt.close(fig)
    SUMMARY["c_vm"] = vm
    SUMMARY["c_phone"] = ph


# ---------------------------------------------------------------- (d) confusion
CLASSES = list(".PNBRQKpnbrqk")


def confusion(rows: list[dict]) -> tuple[np.ndarray, int]:
    m = np.zeros((len(CLASSES), len(CLASSES)), int)
    bad = 0
    for r in rows:
        t = board_to_grid(r["target"].split()[0])
        p = board_to_grid(r.get("pred") or first_board(r.get("raw", "")))
        if t is None or p is None:
            bad += 1
            continue
        for tr, pr in zip(t, p):
            for a, b in zip(tr, pr):
                m[CLASSES.index(a), CLASSES.index(b)] += 1
    return m, bad


def plot_confusion() -> None:
    sets = [("GGUF Q4_K_M imatrix, val50", A / "logs/gguf_gemma0759_q4_k_m-imat_val50.jsonl"),
            ("HF (LoRA), Kaggle test n=1000", A / "outputs/gemma4-e2b-fen_20261109-0759/lora/test_preds.jsonl")]
    lat = A / "logs/lat4_gemma0759_q4_k_m-imat_val50.jsonl"
    if lat.exists():
        sets[0] = ("GGUF Q4_K_M imatrix, val50 (4 threads re-run)", lat)
    sets = [(t, p) for t, p in sets if p.exists()]
    fig, axes = plt.subplots(1, len(sets), figsize=(7 * len(sets), 6.2))
    axes = np.atleast_1d(axes)
    res = {}
    for ax, (title, path) in zip(axes, sets):
        rows = jl(path)
        m, bad = confusion(rows)
        off = m.copy()
        np.fill_diagonal(off, 0)
        ax.imshow(np.log10(m + 1), cmap="Blues")
        for i in range(len(CLASSES)):
            for j in range(len(CLASSES)):
                if m[i, j]:
                    ax.text(j, i, str(m[i, j]), ha="center", va="center", fontsize=6.5,
                            color="red" if i != j else ("w" if m[i, j] > m.max() / 10 else "k"))
        ax.set_xticks(range(len(CLASSES)), ["empty" if c == "." else c for c in CLASSES])
        ax.set_yticks(range(len(CLASSES)), ["empty" if c == "." else c for c in CLASSES])
        ax.set_xlabel("predicted")
        ax.set_ylabel("true")
        n_sq = int(m.sum())
        ax.set_title(f"{title}\n{len(rows)} boards, {n_sq} squares, {int(off.sum())} wrong squares, "
                     f"{bad} unparsable", fontsize=9)
        pairs = sorted(((int(off[i, j]), CLASSES[i], CLASSES[j]) for i in range(13) for j in range(13) if off[i, j]),
                       reverse=True)
        res[title] = {"boards": len(rows), "squares": n_sq, "wrong_squares": int(off.sum()), "unparsable": bad,
                      "top_confusions": [f"{a}->{b}: {n}" for n, a, b in pairs[:10]]}
    fig.suptitle("Gemma 4 E2B run 0759: square-level confusion (red = errors; colour = log count)")
    fig.tight_layout()
    fig.savefig(OUT / "d_confusion_gemma0759.png", dpi=130)
    plt.close(fig)
    SUMMARY["d_confusion"] = res


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    plot_loss()
    plot_by_checkpoint()
    plot_quant()
    plot_confusion()
    (OUT / "intermediate_summary.json").write_text(json.dumps(SUMMARY, indent=1) + "\n")
    print("wrote", ", ".join(sorted(p.name for p in OUT.glob("[abcd]_*.png"))))
