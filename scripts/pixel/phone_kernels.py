"""Measure the Image2FEN Mali kernels on the phone, from the PC, in one go (bundle folder, phone connected by adb).

    python phone_kernels.py --label "USB, 80 %"            # tbo + bench + val50 (duration printed first)
    python phone_kernels.py --only tbo                     # kernels only (test-backend-ops), ~30 min
    python phone_kernels.py --only bench,val50 --fa "GGML_VK_FA_MALI_PREC=f16 GGML_VK_FA_MALI_TILE=32,32"

Needs bin/mali/ in the bundle (scripts/pixel/build_android_mali.sh, then add_ab_pack.py --mali-dir): llama.cpp
5f83714 + one-pass patch + profiling patch + patches/llama.cpp-5f83714-mali-*.patch.

1. tbo (test-backend-ops, Vulkan, I2F_PERF_SHAPES=1), for every configuration: correctness against the
   phone CPU ("test"), then speed ("perf"):
   - FLASH_ATTN_EXT of the vision encoders (head size 64, 12 heads, 1024 / 2304 / 576 patches): the generic
     shader (GGML_VK_FA_MALI=0) and flash_attn_mali.comp in f32 / s16 / f16 with several tiles Br,Bc;
   - MUL_MAT q8_0 and f16 of the encoders: default tiles, GGML_VK_MM_TILE=s|m|l, and other large tiles
     (GGML_VK_WT_L, register use per thread from 128 accumulators down to 32).
   - MUL_MAT of the LLMs at n = 1-16 (patch 3): mul_mat_vec up to 8 (upstream), 12 or 16 columns
     (GGML_VK_MMV_MAX_COLS), and the 4-subgroup workgroup (GGML_VK_DMMV_WG=large).
   The fastest correct configuration of each op (sum of the times of the shapes) is kept.
2. bench: --n images x --rounds (default 5 x 2) with the Mali build, as phone_ab.py (cool-down, reversed
   order): mali_base (new binary, new kernels off, mul_mat_vec at 8 columns), fa (best FA), fa_mm (best FA + best MUL_MAT tile),
   split_fa_mm (encoder on the GPU, LLM on the CPU), and cpu (the bundle's CPU build, same session).
3. val50: the fastest variant of the bench on all the bundle images (--val-n), exact rate printed.

Results: results/kernels/<stamp>/ (tbo_*.txt, tbo_summary.json, choice.json, bench_summary.json / .csv) and one
folder per server run in results/phone/.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import statistics as st
import sys
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import phone_bench as pb  # noqa: E402
from phone_ab import ADB, KEYS, check_tokens, cool_down, expect_prompt_tokens, run_bench  # noqa: E402
from phone_bench_adb import Phone  # noqa: E402

SERVER = "bin/mali/llama-server-vulkan-mali"
TBO = "bin/mali/test-backend-ops-vulkan-mali"

# FLASH_ATTN_EXT configurations: name -> environment
FA_CONFIGS = {"fa_generic": {"GGML_VK_FA_MALI": "0"}}
for _prec in ("f32", "s16", "f16"):
    for _tile in ("32,32", "16,32", "32,64", "64,32", "16,64"):
        FA_CONFIGS[f"fa_{_prec}_{_tile.replace(',', 'x')}"] = {
            "GGML_VK_FA_MALI": "1", "GGML_VK_FA_MALI_PREC": _prec, "GGML_VK_FA_MALI_TILE": _tile}

# MUL_MAT configurations. GGML_VK_WT_L = bs,bm,bn,wm,wn,wmiter,tm,tn,warp (warp 16 on the Mali-G715);
# accumulators per thread = wmiter * tm * tn * (wm * wn / (warp * tm * tn * wmiter)).
MM_CONFIGS = {
    "mm_default": {},
    "mm_s": {"GGML_VK_MM_TILE": "s"},
    "mm_m": {"GGML_VK_MM_TILE": "m"},
    "mm_l": {"GGML_VK_MM_TILE": "l"},
    "mm_l64x64_acc32": {"GGML_VK_MM_TILE": "l", "GGML_VK_WT_L": "128,64,64,32,16,1,4,2,16"},
    "mm_l32x64_acc32": {"GGML_VK_MM_TILE": "l", "GGML_VK_WT_L": "64,32,64,16,32,1,4,2,16"},
    "mm_l64x64_acc64": {"GGML_VK_MM_TILE": "l", "GGML_VK_WT_L": "64,64,64,32,32,2,4,2,16"},
    "mm_l64x128_acc64": {"GGML_VK_MM_TILE": "l", "GGML_VK_WT_L": "128,64,128,32,32,1,4,4,16"},
    "mm_l128x128_acc64": {"GGML_VK_MM_TILE": "l", "GGML_VK_WT_L": "256,128,128,32,32,2,4,2,16"},
    "mm_l128x64_acc64": {"GGML_VK_MM_TILE": "l", "GGML_VK_WT_L": "128,128,64,64,16,2,4,2,16"},
}

# mul_mat_vec configurations (patch 3): columns kept on mul_mat_vec (upstream 8, patched default 16 on ARM)
# and workgroup size (one subgroup by default on the Mali, "large" = 4 subgroups).
MMV_CONFIGS = {
    "mmv_8": {"GGML_VK_MMV_MAX_COLS": "8"},
    "mmv_12": {"GGML_VK_MMV_MAX_COLS": "12"},
    "mmv_16": {"GGML_VK_MMV_MAX_COLS": "16"},
    "mmv_16_large": {"GGML_VK_MMV_MAX_COLS": "16", "GGML_VK_DMMV_WG": "large"},
}

FA_FILTER = ("FLASH_ATTN_EXT", "hsk=64,hsv=64,nh=12")
MM_FILTER = ("MUL_MAT", r"type_a=(q8_0|f16),type_b=f32,m=(768|3072),n=(1024|2304|576),")
MMV_FILTER = ("MUL_MAT", r"type_a=(q4_K|q6_K|q5_0|q8_0|bf16|f16),type_b=f32,m=[0-9]+,n=(1|4|8|9|13|16),")
PERF_RE = re.compile(r"^\s*(\S+\(.*\)):\s+\d+ runs -\s+([\d.]+) us/run .*?([\d.]+) ([GMT]?)FLOPS")


def env_str(env: dict) -> str:
    return " ".join(f"{k}={v}" for k, v in env.items())


def run_tbo(phone: Phone, remote: str, mode: str, op: str, params: str, env: dict, timeout: float) -> str:
    cmd = (f"cd {remote} && {env_str(env)} I2F_PERF_SHAPES=1 ./test-backend-ops-vulkan-mali {mode} "
           f"-o {op} -p '{params}' -b Vulkan0 2>&1")
    return phone.shell(cmd, timeout=timeout, check=False)


def parse_perf(text: str) -> dict:
    """test case -> (us per run, GFLOPS)"""
    res = {}
    for line in text.splitlines():
        m = PERF_RE.match(re.sub(r"\x1b\[[0-9;]*m", "", line))
        if m:
            scale = {"": 1e-9, "M": 1e-3, "G": 1.0, "T": 1e3}[m.group(4)]
            res[m.group(1)] = (float(m.group(2)), float(m.group(3)) * scale)
    return res


def short(case: str) -> str:
    keys = ("type_a", "m", "n", "k", "kv", "nb")
    got = dict(re.findall(r"(\w+)=([^,\]\)]+)", case))
    return ",".join(f"{k}={got[k]}" for k in keys if k in got)


def tbo_stage(phone: Phone, remote: str, out: Path, a) -> dict:
    phone.push(HERE / TBO, "test-backend-ops-vulkan-mali")
    phone.shell(f"chmod 755 {remote}/test-backend-ops-vulkan-mali")
    summary = {}
    for group, configs, (op, params) in (("fa", FA_CONFIGS, FA_FILTER), ("mm", MM_CONFIGS, MM_FILTER),
                                         ("mmv", MMV_CONFIGS, MMV_FILTER)):
        for name, env in configs.items():
            if a.tbo_only and name not in a.tbo_only.split(","):
                continue
            cool_down(phone, a.tbo_pause, a.max_temp, a.max_wait)
            test = run_tbo(phone, remote, "test", op, params, env, 1800)
            ok, fail = test.count("OK"), test.count("FAIL")
            used = "Image2FEN FA path" in test if group == "fa" and env.get("GGML_VK_FA_MALI") == "1" else True
            perf = run_tbo(phone, remote, "perf", op, params, env, 3600) if ok and not fail and used else ""
            (out / f"tbo_{name}.txt").write_text(f"## {env_str(env)}\n## test\n{test}\n## perf\n{perf}")
            times = parse_perf(perf)
            row = {"group": group, "env": env, "ok": ok, "fail": fail, "path_used": used,
                   "total_us": round(sum(t for t, _ in times.values()), 1) if times else None,
                   "cases": {short(c): {"us": t, "gflops": g} for c, (t, g) in times.items()}}
            summary[name] = row
            print(f"{name:22s} ok={ok} fail={fail} path={used} total={row['total_us']} us  " +
                  "  ".join(f"{c}: {v['gflops']:.0f}" for c, v in row["cases"].items()), flush=True)
            (out / "tbo_summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    return summary


def best(summary: dict, group: str, baseline: str) -> str:
    cands = {k: v for k, v in summary.items() if v["group"] == group and v["total_us"] and not v["fail"] and v["path_used"]}
    if not cands:
        return baseline
    return min(cands, key=lambda k: cands[k]["total_us"])


def summarize(runs: dict, out: Path, name: str) -> list:
    rows = []
    for variant, (args, dirs) in runs.items():
        preds = [json.loads(line) for d in dirs for line in open(Path(d) / "predictions.jsonl")]
        row = {"variant": variant, "args": " ".join(args), "n": len(preds), "runs": dirs,
               "exact": st.mean(pb.quick_score(p["raw"], p["target"])["exact"] for p in preds) if preds else None}
        for k in KEYS:
            v = [p[k] for p in preds if p.get(k) is not None]
            row[f"median_{k}"] = round(st.median(v), 1) if v else None
        rows.append(row)
        print(f"{variant:14s} n={row['n']:3d} exact={row['exact']} " +
              " ".join(f"{k.removesuffix('_ms')}={row[f'median_{k}']}" for k in KEYS), flush=True)
    (out / f"{name}.json").write_text(json.dumps(rows, indent=1) + "\n")
    with open(out / f"{name}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=[k for k in rows[0] if k != "runs"] if rows else ["variant"], extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--adb", default="adb.exe" if sys.platform == "win32" else "adb")
    ap.add_argument("--serial")
    ap.add_argument("--only", default="tbo,bench,val50", help="stages: tbo, bench, val50")
    ap.add_argument("--tbo-only", help="comma-separated configuration names of the tbo stage (default: all)")
    ap.add_argument("--fa", help="FA environment for bench/val50 instead of the tbo choice, e.g. "
                                 "'GGML_VK_FA_MALI_PREC=f16 GGML_VK_FA_MALI_TILE=32,32'")
    ap.add_argument("--mm", help="MUL_MAT environment for bench/val50 instead of the tbo choice ('' = default tiles)")
    ap.add_argument("--mmv", help="mul_mat_vec environment for bench/val50 instead of the tbo choice, e.g. "
                    "'GGML_VK_MMV_MAX_COLS=16'")
    ap.add_argument("--n", type=int, default=5, help="bench images per variant and per round")
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--val-n", type=int, default=50)
    ap.add_argument("--pause", type=float, default=60, help="minimum cool-down between server runs (s)")
    ap.add_argument("--tbo-pause", type=float, default=20, help="minimum cool-down between test-backend-ops runs (s)")
    ap.add_argument("--max-temp", type=float, default=36.0)
    ap.add_argument("--max-wait", type=float, default=600)
    ap.add_argument("--label", default="")
    a = ap.parse_args()
    stages = a.only.split(",")
    info = json.loads((HERE / "bundle_info.json").read_text())
    for f in (SERVER, TBO):
        if not (HERE / f).exists():
            sys.exit(f"{f} missing: scripts/pixel/build_android_mali.sh then add_ab_pack.py --mali-dir")
    per_img = 2.0 if "smol" in info.get("family", "smolvlm512") else 12.0
    dur = (len(FA_CONFIGS) + len(MM_CONFIGS) + len(MMV_CONFIGS)) * 90 if "tbo" in stages else 0
    dur += 5 * a.rounds * (15 + a.n * per_img * 1.3 + max(a.pause, 120)) if "bench" in stages else 0
    dur += 60 + a.val_n * per_img * 1.3 if "val50" in stages else 0
    print(f"estimated duration: {dur / 3600:.1f} h", flush=True)

    ADB.extend(["--adb", a.adb, *(["--serial", a.serial] if a.serial else [])])
    remote = info.get("remote", "/data/local/tmp/i2f_gemma")
    ADB.extend(["--remote", remote])
    phone = Phone(a.adb, a.serial, remote)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    out = HERE / "results" / "kernels" / stamp
    out.mkdir(parents=True)
    expect = expect_prompt_tokens(info)

    fa_env, mm_env, mmv_env = {}, {}, {}
    if "tbo" in stages:
        summary = tbo_stage(phone, remote, out, a)
        fa_name, mm_name = best(summary, "fa", "fa_generic"), best(summary, "mm", "mm_default")
        mmv_name = best(summary, "mmv", "mmv_16")
        fa_env, mm_env, mmv_env = FA_CONFIGS[fa_name], MM_CONFIGS[mm_name], MMV_CONFIGS[mmv_name]
        print(f"choice: {fa_name} ({env_str(fa_env)}), {mm_name} ({env_str(mm_env) or 'default tiles'}), "
              f"{mmv_name} ({env_str(mmv_env)})", flush=True)
    else:
        prev = sorted((HERE / "results" / "kernels").glob("*/choice.json"))
        if prev:
            c = json.loads(prev[-1].read_text())
            fa_env, mm_env, mmv_env = c["fa_env"], c["mm_env"], c.get("mmv_env", {})
            print(f"choice from {prev[-1]}", flush=True)
    if a.fa is not None:
        fa_env = dict(kv.split("=", 1) for kv in a.fa.split())
    if a.mm is not None:
        mm_env = dict(kv.split("=", 1) for kv in a.mm.split())
    if a.mmv is not None:
        mmv_env = dict(kv.split("=", 1) for kv in a.mmv.split())
    (out / "choice.json").write_text(json.dumps({"fa_env": fa_env, "mm_env": mm_env, "mmv_env": mmv_env}, indent=1) + "\n")

    def envs(*dicts) -> list:
        return [f"--env={k}={v}" for d in dicts for k, v in d.items()]

    srv = ["--backend", "vulkan", "--server-bin", SERVER]
    variants = {
        "mali_base": [*srv, "--env=GGML_VK_FA_MALI=0", "--env=GGML_VK_MMV_MAX_COLS=8"],  # upstream kernels
        "fa": [*srv, *envs(fa_env, mmv_env)],
        "fa_mm": [*srv, *envs(fa_env, mm_env, mmv_env)],
        "split_fa_mm": [*srv, *envs(fa_env, mm_env, mmv_env), "--server-extra=-dev none -mmdev Vulkan0"],
        "cpu": ["--backend", "cpu"],
    }
    rows = []
    if "bench" in stages:
        runs = {k: (v, []) for k, v in variants.items()}
        first = True
        for rnd in range(a.rounds):
            order = list(variants) if rnd % 2 == 0 else list(variants)[::-1]
            for name in order:
                cool_down(phone, 0 if first else a.pause, a.max_temp, a.max_wait)
                push = ["--push"] if first or name in ("cpu", "mali_base") and rnd == 0 else []
                d = run_bench([*variants[name], "--n", str(a.n), "--tag", f"k_{name}_r{rnd + 1}", *push],
                              f"kernels {stamp} {name} round {rnd + 1}/{a.rounds}. {a.label}")
                first = False
                if d:
                    runs[name][1].append(str(d))
                    check_tokens(d, expect)
        rows = summarize(runs, out, "bench_summary")
    if "val50" in stages:
        ok_rows = [r for r in rows if r["variant"] != "cpu" and r["median_wall_ms"] and r["exact"] == 1.0]
        pick = min(ok_rows, key=lambda r: r["median_wall_ms"])["variant"] if ok_rows else "fa_mm"
        print(f"val50 with {pick}", flush=True)
        cool_down(phone, a.pause, a.max_temp, a.max_wait)
        d = run_bench([*variants[pick], "--n", str(a.val_n), "--tag", f"k_val_{pick}", "--push"],
                      f"kernels {stamp} val {pick}. {a.label}")
        if d:
            check_tokens(d, expect)
            summarize({f"val_{pick}": (variants[pick], [str(d)])}, out, "val_summary")
    print("results in", out)


if __name__ == "__main__":
    main()
