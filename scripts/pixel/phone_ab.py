"""Phase 0 of the kernel plan: A/B of llama.cpp options on the phone, from the PC, on the current bundle.

Run from the bundle folder (the phone connected by adb, as for phone_bench_adb.py):

    python phone_ab.py --label "USB, 80 %"                 # everything for this bundle (duration printed first)
    python phone_ab.py --only ref,nockpt --rounds 1         # a subset
    python phone_ab.py --list
    python phone_ab.py --then ../pixel_bundle_512          # then the same in another bundle, same adb session

The variants depend on the model of the bundle (bundle_info.json "family", else guessed from the template):
"gemma" (Gemma 4 E2B) or "smolvlm512" (SmolVLM 512 px with the one-pass patch). SmolVLM has no SWA, so
the server makes no context checkpoint and "nockpt" does not apply; its "model_q8_0" variant compares
the Q8_0 GGUF of the bundle with the Q4_K_M one.

Each variant is a phone_bench_adb.py run (llama-server on the phone, images sent from the PC) of --n images.
The variants run in --rounds rounds (default 2 x 5 images = 10 per variant), the order reversed every
other round so that the warming of the phone does not favour the first ones, with a cool-down before every
run: at least --pause s, then until Android's thermal status is 0 and the battery is at most
--max-temp degrees C (or --max-wait s). The results go to results/phone/ as usual, one folder per run,
plus results/ab/<stamp>/ab_summary.json and .csv (medians per variant, all rounds pooled).

Then, if the profiling build is in the bundle (bin/prof/, see build_android_vkprof.sh):
  - caps: one image with the profiling server: its log has the "ggml_vulkan: 0 = Mali-G715 ... | fp16 |
    int dot | matrix cores" line (Vulkan features seen by llama.cpp);
  - perf: 2 images with GGML_VK_PERF_LOGGER=1 (time of every Vulkan op, in the server log);
  - test-backend-ops perf, Vulkan and CPU, on the shapes of our graphs (I2F_PERF_SHAPES=1, MUL_MAT and
    CLAMP), output saved to results/ab/<stamp>/.
"""
from __future__ import annotations

import argparse
import csv
import json
import statistics as st
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import phone_bench as pb  # noqa: E402
from phone_bench_adb import Phone  # noqa: E402

PROF = "bin/prof/llama-server-vulkan-prof"
F16 = "mmproj-f16"  # placeholder: replaced by the bundle's extra_mmproj["f16"]

# name -> phone_bench_adb.py arguments
VARIANTS = {  # "--opt=value": the values start with "-"
    "ref": [],
    "nockpt": ["--server-extra=--ctx-checkpoints 0"],
    "mmproj_f16": ["--mmproj", F16],
    "no_coopmat": ["--env=GGML_VK_DISABLE_COOPMAT=1"],
    "no_intdot": ["--env=GGML_VK_DISABLE_INTEGER_DOT_PRODUCT=1"],
    "force_mmvq": ["--env=GGML_VK_FORCE_MMVQ=1"],
    "no_fusion": ["--env=GGML_VK_DISABLE_FUSION=1"],
    "ub8": ["--server-extra=-ub 8"],
    "fa_off": ["--server-extra=-fa off"],
    "hybrid": ["--ngl", "0", "--server-extra=--no-host"],
    # other GGUF of the bundle (add_ab_pack.py --model): token embedding = output head, read at every token
    "tokembd_q6k": ["--model", "q4_k_m_ple4_teq6_k"],
    "tokembd_q4k": ["--model", "q4_k_m_ple4_teq4_k"],
    "model_q8_0": ["--model", "q8_0"],
    # encoder on the GPU, LLM on the CPU in plain CPU buffers (no Vulkan host buffer, no op offload);
    # the 03/12 "hybrid" runs used -ngl 0, which keeps the weights in a Vulkan host buffer
    "split": ["--server-extra=-dev none -mmdev Vulkan0"],
    "cpu": ["--backend", "cpu"],  # CPU-only build, same cool-down as the GPU runs
}
FAMILY_VARIANTS = {
    "gemma": ["ref", "nockpt", "mmproj_f16", "no_coopmat", "no_intdot", "force_mmvq", "no_fusion", "ub8",
              "fa_off", "hybrid", "split", "tokembd_q6k", "tokembd_q4k"],
    "smolvlm512": ["ref", "split", "cpu", "model_q8_0", "mmproj_f16", "no_coopmat", "no_intdot", "force_mmvq",
                   "no_fusion", "ub8", "hybrid"],
}
# typical seconds per image on the phone (Vulkan, Pixel 8 Pro), for the duration estimate only
SECONDS_PER_IMAGE = {"gemma": 20, "smolvlm512": 4.5}
GEMMA_GRID = {256: 256, 120: 121, 70: 64}  # --image-max-tokens -> image tokens at 448 px


def expect_prompt_tokens(info: dict) -> int | None:
    """Prompt tokens every image should give: image tokens + 22 text tokens (same prompt for both models)."""
    if info.get("expect_prompt_tokens"):
        return info["expect_prompt_tokens"]
    if family(info) == "smolvlm512":
        return 64 + 22  # with the one-pass patch; without it the image is encoded twice (more tokens)
    args = info.get("server_args", [])
    if "--image-max-tokens" in args:
        return GEMMA_GRID.get(int(args[args.index("--image-max-tokens") + 1]), 0) + 22 or None
    return None


def family(info: dict) -> str:
    return info.get("family") or ("gemma" if "gemma" in info.get("template", "") else "smolvlm512")


def variants_for(info: dict, bundle: Path, only: str | None = None, quiet: bool = False) -> list:
    fam = family(info)
    names = only.split(",") if only else list(FAMILY_VARIANTS[fam])
    keep = []
    for name in names:
        args = VARIANTS[name]
        why = None
        if name == "mmproj_f16":
            f16 = (info.get("extra_mmproj") or {}).get("f16")
            if not (f16 and (bundle / f16).exists()):
                why = "no F16 mmproj in this bundle"
        elif "--model" in args and args[args.index("--model") + 1] not in info["models"]:
            why = f"model {args[args.index('--model') + 1]} not in this bundle"
        elif "--model" in args and not (bundle / info["models"][args[args.index("--model") + 1]]).exists():
            why = f"{info['models'][args[args.index('--model') + 1]]} listed but not copied to this folder"
        elif name == "nockpt" and fam != "gemma":
            why = "no SWA: the server makes no checkpoint"
        if why:
            if not quiet:
                print(f"{name}: skipped ({why})", flush=True)
        else:
            keep.append(name)
    return keep


def estimate_s(info: dict, bundle: Path, a, prof: bool) -> float:
    """Rough duration: per run, server start ~15 s + images + average cool-down ~120 s."""
    per_img = SECONDS_PER_IMAGE[family(info)]
    runs = len(variants_for(info, bundle, a.only, quiet=True)) * a.rounds
    total = runs * (15 + a.n * per_img * 1.1 + max(a.pause, 120))
    if prof:
        total += 2 * (15 + 3 * per_img * 2 + 120) + (0 if a.skip_tbo else 2 * 900)
    return total
KEYS = ("wall_ms", "image_encode_ms", "image_decode_ms", "text_prefill_ms", "predicted_ms")


ADB: list = []  # --adb / --serial, forwarded to every phone_bench_adb.py run


def run_bench(args: list, label: str) -> Path | None:
    cmd = [sys.executable, str(HERE / "phone_bench_adb.py"), *ADB, *args, "--label", label]
    print(">>", " ".join(cmd[1:]), flush=True)
    out = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    sys.stdout.write(out.stdout[-3000:])
    if out.returncode != 0:
        print(f"!! failed ({out.returncode}): {out.stderr.strip()[-1500:]}", flush=True)
    for line in out.stdout.splitlines()[::-1]:
        if line.startswith("results in "):
            return Path(line.removeprefix("results in ").strip())
    return None


def cool_down(phone: Phone, pause: float, max_temp: float, max_wait: float) -> dict:
    time.sleep(pause)
    t0 = time.time()
    while True:
        s = phone.state()
        temp = int(s.get("battery_temperature", "0")) / 10
        if (s.get("thermal_status", 0) == 0 and temp <= max_temp) or time.time() - t0 > max_wait:
            print(f"   cool-down done: battery {temp:.1f} C, thermal status {s.get('thermal_status')}, "
                  f"{pause + time.time() - t0:.0f} s", flush=True)
            return s
        time.sleep(15)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--adb", default="adb.exe" if sys.platform == "win32" else "adb")
    ap.add_argument("--serial")
    ap.add_argument("--n", type=int, default=5, help="images per variant and per round")
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--only", help="comma-separated variants (default: all, see --list)")
    ap.add_argument("--skip-prof", action="store_true", help="no caps / perf / test-backend-ops passes")
    ap.add_argument("--pause", type=float, default=60, help="minimum cool-down between runs (s)")
    ap.add_argument("--max-temp", type=float, default=36.0, help="battery temperature to wait for (C)")
    ap.add_argument("--max-wait", type=float, default=600, help="longest cool-down (s)")
    ap.add_argument("--label", default="")
    ap.add_argument("--list", action="store_true", help="print the variants and exit")
    ap.add_argument("--then", action="append", default=[], type=Path,
                    help="another bundle folder to run afterwards in the same session (repeatable)")
    ap.add_argument("--skip-tbo", action="store_true", help="no test-backend-ops (already run in this session)")
    a = ap.parse_args()
    info = json.loads((HERE / "bundle_info.json").read_text())
    if a.list:
        print(f"family: {family(info)}")
        for k in variants_for(info, HERE):
            print(f"{k}: {' '.join(VARIANTS[k]) or '(bundle settings)'}")
        return
    total = estimate_s(info, HERE, a, not a.skip_prof)
    for b in a.then:
        total += estimate_s(json.loads((b / "bundle_info.json").read_text()), b, a, not a.skip_prof)
    print(f"estimated duration (this bundle{' + ' + str(len(a.then)) + ' more' if a.then else ''}): "
          f"{total / 3600:.1f} h", flush=True)

    ADB.extend(["--adb", a.adb, *(["--serial", a.serial] if a.serial else [])])
    remote = info.get("remote", "/data/local/tmp/i2f_gemma")
    ADB.extend(["--remote", remote])  # one folder on the phone per bundle
    phone = Phone(a.adb, a.serial, remote)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    out = HERE / "results" / "ab" / stamp
    out.mkdir(parents=True)
    names = variants_for(info, HERE, a.only)
    f16 = (info.get("extra_mmproj") or {}).get("f16")
    expect = expect_prompt_tokens(info)

    runs: dict[str, list] = {n: [] for n in names}
    first = True
    for rnd in range(a.rounds):
        order = names if rnd % 2 == 0 else names[::-1]
        for name in order:
            cool_down(phone, 0 if first else a.pause, a.max_temp, a.max_wait)
            args = [x if x != F16 else f16 for x in VARIANTS[name]]
            extra = ["--push"] if first or name == "mmproj_f16" or "--model" in VARIANTS[name] or "--backend" in VARIANTS[name] else []
            d = run_bench(["--backend", "vulkan", "--n", str(a.n), "--tag", f"ab_{name}_r{rnd + 1}", *extra, *args],
                          f"A/B {stamp} {name} round {rnd + 1}/{a.rounds}. {a.label}")
            first = False
            if d:
                runs[name].append(str(d))
                check_tokens(d, expect)

    rows = []
    for name, dirs in runs.items():
        preds = [json.loads(line) for d in dirs for line in open(Path(d) / "predictions.jsonl")]
        row = {"variant": name, "args": " ".join(VARIANTS[name]), "n": len(preds), "runs": dirs,
               "exact": st.mean(pb.quick_score(p["raw"], p["target"])["exact"] for p in preds) if preds else None}
        for k in KEYS:
            v = [p[k] for p in preds if p.get(k) is not None]
            row[f"median_{k}"] = round(st.median(v), 1) if v else None
        rows.append(row)
        print(f"{name:12s} n={row['n']:3d} exact={row['exact']} " +
              " ".join(f"{k.removesuffix('_ms')}={row[f'median_{k}']}" for k in KEYS), flush=True)
    (out / "ab_summary.json").write_text(json.dumps(rows, indent=1) + "\n")
    with open(out / "ab_summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=[k for k in rows[0] if k != "runs"] if rows else ["variant"],
                           extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)

    if a.skip_prof or not (HERE / PROF).exists():
        print("profiling passes skipped" + ("" if a.skip_prof else f" ({PROF} not in the bundle)"))
        print("A/B results in", out)
        run_next(a)
        return
    prof = ["--backend", "vulkan", "--server-bin", PROF, "--push"]
    cool_down(phone, a.pause, a.max_temp, a.max_wait)
    d = run_bench([*prof, "--n", "1", "--tag", "caps"], f"A/B {stamp} caps")
    if d:
        caps = [line for line in open(Path(d) / "llama.log", encoding="utf-8", errors="replace")
                if "ggml_vulkan:" in line]
        (out / "vulkan_caps.txt").write_text("".join(caps))
        print("".join(caps), flush=True)
    cool_down(phone, a.pause, a.max_temp, a.max_wait)
    d = run_bench([*prof, "--n", "2", "--tag", "perf_logger", "--env=GGML_VK_PERF_LOGGER=1"], f"A/B {stamp} perf logger")
    if d:
        check_tokens(d, expect)  # the profiling build must have the one-pass patch too
    for backend, binary in () if a.skip_tbo else (("Vulkan0", "test-backend-ops-vulkan-prof"), ("CPU", "test-backend-ops-cpu")):
        cool_down(phone, a.pause, a.max_temp, a.max_wait)
        phone.push(HERE / "bin" / "prof" / binary, binary)
        phone.shell(f"chmod 755 {remote}/{binary}")
        print(f">> {binary} perf -b {backend}", flush=True)
        res = phone.shell(f"cd {remote} && I2F_PERF_SHAPES=1 ./{binary} perf -o MUL_MAT,CLAMP -b {backend} 2>&1",
                          timeout=3600, check=False)
        (out / f"test_backend_ops_{backend}.txt").write_text(res)
        print(res[-2500:], flush=True)
    print("A/B results in", out)
    a.skip_tbo = True  # the shapes of every model are in one run
    run_next(a)


def check_tokens(run_dir, expect: int | None) -> None:
    if not expect:
        return
    toks = [json.loads(line).get("prompt_tokens") for line in open(Path(run_dir) / "predictions.jsonl")]
    if any(t != expect for t in toks):
        print(f"!! WARNING {run_dir}: prompt_tokens {sorted(set(toks))}, expected {expect} "
              "(one-pass patch missing from this llama-server?)", flush=True)


def run_next(a) -> None:
    if not a.then:
        return
    nxt, rest = a.then[0], a.then[1:]
    cmd = [sys.executable, str(nxt / "phone_ab.py"), "--adb", a.adb, *(["--serial", a.serial] if a.serial else []),
           "--n", str(a.n), "--rounds", str(a.rounds), "--pause", str(a.pause), "--max-temp", str(a.max_temp),
           "--max-wait", str(a.max_wait), "--label", a.label, *(["--skip-prof"] if a.skip_prof else []),
           *(["--skip-tbo"] if a.skip_tbo else []), *[x for b in rest for x in ("--then", str(b))]]
    print(">>> next bundle:", nxt, flush=True)
    subprocess.run(cmd, cwd=nxt, check=False)


if __name__ == "__main__":
    main()
