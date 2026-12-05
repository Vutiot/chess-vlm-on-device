"""Add the phase-0 measurement pack to an existing Pixel bundle (in place, outside git).

Copies the current phone_bench.py / phone_bench_adb.py / phone_ab.py, the profiling builds
(build_android_vkprof.sh: llama-server and test-backend-ops for Vulkan, test-backend-ops for CPU) into
bin/prof/, optionally an F16 mmproj (vision only) for the mmproj_f16 variant, records them in
bundle_info.json and rewrites SHA256SUMS. Only the new or updated files need to be copied to the PC.

    python scripts/pixel/add_ab_pack.py outputs/pixel_bundle_gemma_ple4 \
        --mmproj-f16 outputs/gemma4-e2b-fen_20261109-0759/gguf/mmproj-gemma4-e2b-fen0759-f16-noaudio.gguf
    python scripts/pixel/add_ab_pack.py outputs/pixel_bundle_512 \
        --mmproj-f16 outputs/smolvlm-256m-fen512_20261203-0744/gguf/mmproj-smolvlm-fen512-f16.gguf

Bundles made before phone_bench_adb.py (pixel_bundle_512) have no Android build: the one-pass builds
of ~/llama.cpp-onepass/stripped (5f83714 + patches/llama.cpp-5f83714-idefics3-onepass.patch, the ones of
the 03/12 runs) are added as bin/cpu and bin/vulkan, with the server log at -lv 4 (per-step timings)
and their own folder on the phone.
"""
import argparse
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_pixel_bundle import sha256  # noqa: E402

PROF = {"llama-server-vulkan-prof": "llama-server-vulkan-prof", "test-backend-ops-vulkan-prof": "test-backend-ops-vulkan-prof",
        "test-backend-ops-cpu": "test-backend-ops-cpu"}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("bundle", type=Path)
    ap.add_argument("--prof-dir", type=Path, default=Path.home() / "llama.cpp-vkprof/stripped")
    ap.add_argument("--mmproj-f16", type=Path, help="F16 mmproj to add (variant mmproj_f16)")
    ap.add_argument("--model", action="append", default=[], metavar="KEY=PATH",
                    help="another GGUF for an A/B variant, e.g. q4_k_m_ple4_teq6_k=outputs/.../x.gguf")
    ap.add_argument("--mali-dir", type=Path,
                    help="stripped/ of build_android_mali.sh: adds bin/mali/ and phone_kernels.py")
    ap.add_argument("--onepass-dir", type=Path, default=Path.home() / "llama.cpp-onepass/stripped",
                    help="Android builds with the one-pass patch, for bundles without bin/")
    a = ap.parse_args()
    info_path = a.bundle / "bundle_info.json"
    info = json.loads(info_path.read_text())
    if "android_bin" not in info:  # SmolVLM bundle of 03/12
        for backend, src in (("cpu", "llama-server-onepass"), ("vulkan", "llama-server-vulkan-onepass")):
            (a.bundle / "bin" / backend).mkdir(parents=True, exist_ok=True)
            shutil.copy2(a.onepass_dir / src, a.bundle / "bin" / backend / "llama-server")
        info["android_bin"] = {"cpu": "bin/cpu/llama-server", "vulkan": "bin/vulkan/llama-server"}
        info["llama_cpp_patch"] = "patches/llama.cpp-5f83714-idefics3-onepass.patch"
        info.setdefault("template", "smolvlm.jinja")
        info.setdefault("server_log_verbosity", 4)
        info.setdefault("family", "smolvlm512")
        info.setdefault("remote", "/data/local/tmp/i2f_smol512")
    for name in ("phone_bench.py", "phone_bench_adb.py", "phone_ab.py"):
        shutil.copy2(ROOT / "scripts/pixel" / name, a.bundle / name)
    (a.bundle / "bin/prof").mkdir(parents=True, exist_ok=True)
    for src, dst in PROF.items():
        if not (a.prof_dir / src).exists():
            sys.exit(f"{a.prof_dir / src} is missing: run scripts/pixel/build_android_vkprof.sh")
        shutil.copy2(a.prof_dir / src, a.bundle / "bin/prof" / dst)
    info["prof_bin"] = {k: f"bin/prof/{v}" for k, v in PROF.items()}
    info["prof_patch"] = "patches/llama.cpp-5f83714-vk-profiling.patch"
    if a.mali_dir:
        (a.bundle / "bin/mali").mkdir(parents=True, exist_ok=True)
        for name in ("llama-server-vulkan-mali", "test-backend-ops-vulkan-mali"):
            shutil.copy2(a.mali_dir / name, a.bundle / "bin/mali" / name)
        shutil.copy2(ROOT / "scripts/pixel/phone_kernels.py", a.bundle / "phone_kernels.py")
        info["mali_bin"] = {"server": "bin/mali/llama-server-vulkan-mali", "tbo": "bin/mali/test-backend-ops-vulkan-mali"}
        info["mali_patches"] = sorted(p.name for p in (ROOT / "patches").glob("llama.cpp-5f83714-mali-*.patch"))
    if a.mmproj_f16:
        shutil.copy2(a.mmproj_f16, a.bundle / a.mmproj_f16.name)
        info["extra_mmproj"] = {"f16": a.mmproj_f16.name}
        info["sha256"][a.mmproj_f16.name] = sha256(a.bundle / a.mmproj_f16.name)
    for spec in a.model:
        key, path = spec.split("=", 1)
        path = Path(path)
        shutil.copy2(path, a.bundle / path.name)
        info["models"][key] = path.name
        info["sha256"][path.name] = sha256(a.bundle / path.name)
    info_path.write_text(json.dumps(info, indent=1) + "\n")
    files = sorted(p for p in a.bundle.rglob("*") if p.is_file() and p.name != "SHA256SUMS"
                   and "results" not in p.relative_to(a.bundle).parts)
    (a.bundle / "SHA256SUMS").write_text("".join(f"{sha256(p)}  {p.relative_to(a.bundle)}\n" for p in files))
    print(f"{a.bundle}: pack added ({len(files)} files in SHA256SUMS)")


if __name__ == "__main__":
    main()
