"""Phase 0 of the kernel plan: A/B of llama.cpp options on the phone, from the PC, on the current bundle.

Run from the bundle folder (the phone connected by adb, as for phone_bench_adb.py):

    python phone_ab.py --label "USB, 80 %"                 # everything: about 2 to 3 h
    python phone_ab.py --only ref,nockpt --rounds 1         # a subset
    python phone_ab.py --list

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
}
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
    a = ap.parse_args()
    if a.list:
        print("\n".join(f"{k}: {' '.join(v) or '(bundle settings)'}" for k, v in VARIANTS.items()))
        return

    ADB.extend(["--adb", a.adb, *(["--serial", a.serial] if a.serial else [])])
    info = json.loads((HERE / "bundle_info.json").read_text())
    remote = info.get("remote", "/data/local/tmp/i2f_gemma")
    phone = Phone(a.adb, a.serial, remote)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    out = HERE / "results" / "ab" / stamp
    out.mkdir(parents=True)
    names = a.only.split(",") if a.only else list(VARIANTS)
    f16 = (info.get("extra_mmproj") or {}).get("f16")
    if "mmproj_f16" in names and not (f16 and (HERE / f16).exists()):
        print("mmproj_f16: no F16 mmproj in this bundle, skipped", flush=True)
        names.remove("mmproj_f16")
    for name in [n for n in names if "--model" in VARIANTS[n]]:
        key = VARIANTS[name][VARIANTS[name].index("--model") + 1]
        if key not in info["models"]:
            print(f"{name}: model {key} not in this bundle, skipped", flush=True)
            names.remove(name)

    runs: dict[str, list] = {n: [] for n in names}
    first = True
    for rnd in range(a.rounds):
        order = names if rnd % 2 == 0 else names[::-1]
        for name in order:
            cool_down(phone, 0 if first else a.pause, a.max_temp, a.max_wait)
            args = [x if x != F16 else f16 for x in VARIANTS[name]]
            extra = ["--push"] if first or name == "mmproj_f16" or "--model" in VARIANTS[name] else []
            d = run_bench(["--backend", "vulkan", "--n", str(a.n), "--tag", f"ab_{name}_r{rnd + 1}", *extra, *args],
                          f"A/B {stamp} {name} round {rnd + 1}/{a.rounds}. {a.label}")
            first = False
            if d:
                runs[name].append(str(d))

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
    run_bench([*prof, "--n", "2", "--tag", "perf_logger", "--env=GGML_VK_PERF_LOGGER=1"], f"A/B {stamp} perf logger")
    for backend, binary in (("Vulkan0", "test-backend-ops-vulkan-prof"), ("CPU", "test-backend-ops-cpu")):
        cool_down(phone, a.pause, a.max_temp, a.max_wait)
        phone.push(HERE / "bin" / "prof" / binary, binary)
        phone.shell(f"chmod 755 {remote}/{binary}")
        print(f">> {binary} perf -b {backend}", flush=True)
        res = phone.shell(f"cd {remote} && I2F_PERF_SHAPES=1 ./{binary} perf -o MUL_MAT,CLAMP -b {backend} 2>&1",
                          timeout=3600, check=False)
        (out / f"test_backend_ops_{backend}.txt").write_text(res)
        print(res[-2500:], flush=True)
    print("A/B results in", out)


if __name__ == "__main__":
    main()
