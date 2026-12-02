"""Build the folder to copy to the phone (outside git): models, resized images, scripts, checksums.

Images: the first 50 of the Kaggle val split, the set used for every GGUF result on the VM
(results/README.md, sections 3 and 10), resized on the VM exactly as in the evaluation (512 px for
SmolVLM), so that the phone has nothing to preprocess.
"""
import argparse
import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
import yaml  # noqa: E402

from image2fen.data import MAX_NEW_TOKENS, PROMPT, FenSFTDataset  # noqa: E402
from image2fen.eval import load_dataset  # noqa: E402

GGUF = ROOT / "outputs/smolvlm-256m-fen_20261109-0943/gguf"
MODELS = {"q4_k_m": "smolvlm-fen-q4_k_m.gguf", "q8_0": "smolvlm-fen-q8_0.gguf"}
MMPROJ = "mmproj-smolvlm-fen-q8_0-1024.gguf"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def preproc_image_size(mmproj: Path, llama: Path) -> int:
    code = ("import sys; from gguf import GGUFReader; "
            "print(int(GGUFReader(sys.argv[1]).fields['clip.vision.preproc_image_size'].contents()))")
    out = subprocess.run([sys.executable, "-c", code, str(mmproj)], capture_output=True, text=True,
                         env={"PYTHONPATH": str(llama / "gguf-py")}, check=True)
    return int(out.stdout)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=ROOT / "outputs/pixel_bundle")
    ap.add_argument("--models", nargs="+", default=["q4_k_m"], choices=sorted(MODELS))
    ap.add_argument("--dataset", type=Path, default=ROOT / "configs/datasets/kaggle_val.yaml")
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--config", type=Path, default=ROOT / "configs/smolvlm_256m.yaml")
    ap.add_argument("--llama", type=Path, default=Path.home() / "llama.cpp")
    a = ap.parse_args()
    if a.out.exists():
        sys.exit(f"{a.out} already exists: choose another --out")

    mmproj = GGUF / MMPROJ
    if not mmproj.exists():
        sys.exit(f"{mmproj} is missing: run scripts/run_after_reboot.sh (step 1) first")
    if preproc_image_size(mmproj, a.llama) != 1024:
        sys.exit(f"{mmproj} is not set to 1024 px")
    image_size = yaml.safe_load(a.config.read_text())["image_size"]
    dataset, rows = load_dataset(a.dataset, a.n)
    commit = subprocess.run(["git", "-C", str(a.llama), "rev-parse", "HEAD"], capture_output=True,
                            text=True, check=True).stdout.strip()

    (a.out / "images").mkdir(parents=True)
    for name in [MODELS[m] for m in a.models] + [MMPROJ]:
        shutil.copy2(GGUF / name, a.out / name)
    for name in ("phone_bench.py", "run_on_phone.sh"):
        shutil.copy2(ROOT / "scripts/pixel" / name, a.out / name)
    shutil.copy2(ROOT / "configs/smolvlm.jinja", a.out / "smolvlm.jinja")

    ds = FenSFTDataset(rows, image_size=image_size)
    with open(a.out / "manifest.jsonl", "w") as f:
        for i, r in enumerate(rows):
            path = a.out / "images" / f"{i:05d}.png"
            ds.load_image(i, train=False).save(path)  # the exact image the VM evaluation sends
            f.write(json.dumps({"id": i, "file": f"images/{path.name}", "fen": r["fen"],
                                "source": Path(r["image"]).name, "sha256": sha256(path)}) + "\n")
    info = {"dataset": dataset["name"], "dataset_config": str(a.dataset.relative_to(ROOT)), "n": len(rows),
            "image_size": image_size, "prompt": PROMPT, "max_new_tokens": MAX_NEW_TOKENS,
            "models": {m: MODELS[m] for m in a.models}, "mmproj": MMPROJ, "llama_cpp_commit": commit,
            "sha256": {n: sha256(a.out / n) for n in [MODELS[m] for m in a.models] + [MMPROJ]}}
    (a.out / "bundle_info.json").write_text(json.dumps(info, indent=1) + "\n")
    files = sorted(p for p in a.out.rglob("*") if p.is_file() and p.name != "SHA256SUMS")
    (a.out / "SHA256SUMS").write_text("".join(f"{sha256(p)}  {p.relative_to(a.out)}\n" for p in files))
    size = sum(p.stat().st_size for p in files) / 1e6
    print(f"{a.out}: {len(files)} files, {size:.0f} MB, llama.cpp {commit[:7]}")


if __name__ == "__main__":
    main()
