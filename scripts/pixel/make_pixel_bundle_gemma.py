"""Build the Pixel bundle for Gemma 4 E2B (outside git): GGUF, mmproj, images, Android binaries, scripts.

Same layout as the SmolVLM bundles (make_pixel_bundle.py), plus:
- the Android llama-server builds in bin/cpu/ and bin/vulkan/ (same llama.cpp commit as the VM run);
- bundle_info.json keys read by phone_bench.py: template, server_args, cli_args, server_log_verbosity.

Default: run 0759, Q4_K_M imatrix with the per-layer embeddings in Q4_K ("ple4", 98 % on val50 on the
VM), mmproj Q8_0 (the one used for every Gemma GGUF result on the VM), the first 50 Kaggle val images
resized to 448 px exactly as in the evaluation, 256 image tokens as in scripts/eval_quants_4threads.sh.
Another run: --run outputs/<run> --name <GGUF prefix> --image-tokens <llama.cpp budget> --train-run "<text>".
"""
import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import yaml  # noqa: E402

from image2fen.data import MAX_NEW_TOKENS, PROMPT, FenSFTDataset  # noqa: E402
from image2fen.eval import load_dataset  # noqa: E402
from make_pixel_bundle import sha256  # noqa: E402

TEMPLATE = "gemma4_nothink.jinja"
# Android arm64 builds of ~/llama.cpp-onepass (commit 5f83714 + the Idefics3 one-pass patch, which only
# changes the SmolVLM preprocessing), statically linked, stripped: the binaries of the SmolVLM phone runs.
ANDROID_BIN = {"cpu": "llama-server-onepass", "vulkan": "llama-server-vulkan-onepass"}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=ROOT / "outputs/pixel_bundle_gemma_ple4")
    ap.add_argument("--dataset", type=Path, default=ROOT / "configs/datasets/kaggle_val.yaml")
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--config", type=Path, default=ROOT / "configs/gemma4_e2b.yaml")
    ap.add_argument("--llama", type=Path, default=Path.home() / "llama.cpp-onepass")
    ap.add_argument("--run", type=Path, default=ROOT / "outputs/gemma4-e2b-fen_20261109-0759")
    ap.add_argument("--name", default="gemma4-e2b-fen0759", help="GGUF file prefix in <run>/gguf")
    ap.add_argument("--mmproj", help="mmproj file name in <run>/gguf (default: mmproj-<name>-q8_0.gguf)")
    ap.add_argument("--image-tokens", default="256", help="llama.cpp --image-min/max-tokens (70 = 8x8 tokens)")
    ap.add_argument("--train-run", default="gemma4-e2b-fen_20261109-0759 (QLoRA, 448 px, 256 image tokens)")
    a = ap.parse_args()
    GGUF = a.run / "gguf"
    MODELS = {"q4_k_m_ple4": f"{a.name}-q4_k_m-imat-ple4.gguf"}
    MMPROJ = a.mmproj or f"mmproj-{a.name}-q8_0.gguf"
    IMAGE_ARGS = ["--image-min-tokens", a.image_tokens, "--image-max-tokens", a.image_tokens]
    if a.out.exists():
        sys.exit(f"{a.out} already exists: choose another --out")

    names = [*MODELS.values(), MMPROJ]
    for name in names:
        if not (GGUF / name).exists():
            sys.exit(f"{GGUF / name} is missing")
    bins = {k: a.llama / "stripped" / v for k, v in ANDROID_BIN.items()}
    for path in bins.values():
        if not path.exists():
            sys.exit(f"{path} is missing")
    image_size = yaml.safe_load(a.config.read_text())["image_size"]
    dataset, rows = load_dataset(a.dataset, a.n)
    commit = subprocess.run(["git", "-C", str(a.llama), "rev-parse", "HEAD~1"], capture_output=True,
                            text=True, check=True).stdout.strip()  # HEAD is the local one-pass patch

    (a.out / "images").mkdir(parents=True)
    for name in names:
        shutil.copy2(GGUF / name, a.out / name)
    for backend, path in bins.items():
        (a.out / "bin" / backend).mkdir(parents=True)
        shutil.copy2(path, a.out / "bin" / backend / "llama-server")  # same name as in a Termux build
    for name in ("phone_bench.py", "phone_bench_adb.py", "run_on_phone.sh"):
        shutil.copy2(ROOT / "scripts/pixel" / name, a.out / name)
    shutil.copy2(ROOT / "configs" / TEMPLATE, a.out / TEMPLATE)

    ds = FenSFTDataset(rows, image_size=image_size)
    with open(a.out / "manifest.jsonl", "w") as f:
        for i, r in enumerate(rows):
            path = a.out / "images" / f"{i:05d}.png"
            ds.load_image(i, train=False).save(path)  # the exact image the VM evaluation sends
            f.write(json.dumps({"id": i, "file": f"images/{path.name}", "fen": r["fen"],
                                "source": Path(r["image"]).name, "sha256": sha256(path)}) + "\n")
    info = {"dataset": dataset["name"], "dataset_config": str(a.dataset.relative_to(ROOT)), "n": len(rows),
            "image_size": image_size, "prompt": PROMPT, "max_new_tokens": MAX_NEW_TOKENS,
            "models": MODELS, "mmproj": MMPROJ, "template": TEMPLATE,
            "server_args": IMAGE_ARGS, "cli_args": IMAGE_ARGS, "server_log_verbosity": 4,
            "android_bin": {k: f"bin/{k}/llama-server" for k in bins},
            "llama_cpp_commit": commit, "llama_cpp_patch": "patches/llama.cpp-5f83714-idefics3-onepass.patch",
            "train_run": a.train_run,
            "sha256": {n: sha256(a.out / n) for n in names}}
    (a.out / "bundle_info.json").write_text(json.dumps(info, indent=1) + "\n")
    files = sorted(p for p in a.out.rglob("*") if p.is_file() and p.name != "SHA256SUMS")
    (a.out / "SHA256SUMS").write_text("".join(f"{sha256(p)}  {p.relative_to(a.out)}\n" for p in files))
    size = sum(p.stat().st_size for p in files) / 1e9
    print(f"{a.out}: {len(files)} files, {size:.2f} GB, llama.cpp {commit[:7]} + one-pass patch")


if __name__ == "__main__":
    main()
