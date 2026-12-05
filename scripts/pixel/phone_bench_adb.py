"""Run the bundle's llama-server on an Android phone through adb, from a PC (Windows: adb.exe). Standard library only.

The server runs on the phone (/data/local/tmp/<dir>, started by adb shell); the PC sends the bundle images
through adb forward, one request at a time, and reads the per-image steps from the server log on the phone.
Same requests, outputs and summary as phone_bench.py (results/phone/<run>/: predictions.jsonl,
run_info.json, summary.json, llama.log).

  python phone_bench_adb.py --serial <adb serial or ip:5555> --backend vulkan --push   # first run: copies the files
  python phone_bench_adb.py --serial <...> --backend cpu
  python phone_bench_adb.py --serial <...> --backend vulkan --n 3                      # quick test

Before starting, it stops every llama-server* process on the phone and refuses to run if one is still
alive or if the server log says the port could not be bound (a stale server would answer in its place).
"""
from __future__ import annotations

import argparse
import json
import re
import shlex
import subprocess
import sys
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import phone_bench as pb  # noqa: E402


class Phone:
    def __init__(self, adb: str, serial: str | None, remote: str):
        self.base = [adb, *(["-s", serial] if serial else [])]
        self.remote = remote

    def run(self, *args: str, timeout: float = 60, check: bool = True) -> str:
        p = subprocess.run([*self.base, *args], capture_output=True, text=True, timeout=timeout,
                           encoding="utf-8", errors="replace")
        if check and p.returncode != 0:
            sys.exit(f"adb {' '.join(args)[:120]} failed ({p.returncode}): {p.stderr.strip()[-500:]}")
        return p.stdout

    def shell(self, cmd: str, timeout: float = 60, check: bool = True) -> str:
        return self.run("shell", cmd, timeout=timeout, check=check)

    def size(self, name: str) -> int:
        out = self.shell(f"stat -c %s {self.remote}/{name} 2>/dev/null", check=False).strip()
        return int(out) if out.isdigit() else -1

    def push(self, local: Path, name: str) -> None:
        if self.size(name) == local.stat().st_size:
            print(f"  {name}: already on the phone", flush=True)
            return
        print(f"  {name}: pushing {local.stat().st_size / 1e6:.0f} MB", flush=True)
        self.run("push", str(local), f"{self.remote}/{name}", timeout=3600)

    def servers(self) -> list:
        return [line for line in self.shell("ps -A -o PID,NAME", check=False).splitlines()
                if "llama-server" in line]

    def stop_servers(self) -> None:
        self.shell("pkill llama-server", check=False)  # by process name: -f would match this shell
        for _ in range(50):
            if not self.servers():
                return
            time.sleep(0.2)
        sys.exit(f"a llama-server is still running on the phone: {self.servers()}")

    def state(self) -> dict:
        s = {"model": self.shell("getprop ro.product.model", check=False).strip(),
             "android": self.shell("getprop ro.build.version.release", check=False).strip()}
        battery = self.shell("dumpsys battery", check=False)
        for key in ("level", "temperature", "AC powered", "USB powered", "status"):
            m = re.search(rf"^\s*{key}: (.+)$", battery, re.M)
            if m:
                s[f"battery_{key.replace(' ', '_').lower()}"] = m.group(1).strip()
        m = re.search(r"Thermal Status: (\d+)", self.shell("dumpsys thermalservice", check=False))
        if m:
            s["thermal_status"] = int(m.group(1))
        return s


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--adb", default="adb.exe" if sys.platform == "win32" else "adb")
    ap.add_argument("--serial", help="adb device (adb devices), e.g. 192.168.x.x:5555")
    ap.add_argument("--backend", choices=["cpu", "vulkan"], default="vulkan")
    ap.add_argument("--ngl", type=int, help="layers on the GPU (default: 99 with vulkan, none with cpu)")
    ap.add_argument("--model", help="a key of bundle_info.json models (default: the first one)")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--n", type=int, help="first n images only (test)")
    ap.add_argument("--warmup", type=int, default=1, help="requests on the first image, not recorded")
    ap.add_argument("--port", type=int, default=8090)
    ap.add_argument("--remote", default="/data/local/tmp/i2f_gemma", help="folder on the phone")
    ap.add_argument("--push", action="store_true", help="copy model, mmproj, template and binary first")
    ap.add_argument("--label", default="", help="free text kept in run_info.json, e.g. 'USB, 80 %%'")
    ap.add_argument("--timeout", type=float, default=900, help="seconds per image")
    ap.add_argument("--server-extra", default="", help="more llama-server arguments, e.g. '--ctx-checkpoints 0'")
    ap.add_argument("--env", action="append", default=[],
                    help="VAR=value for llama-server on the phone, e.g. GGML_VK_PERF_LOGGER=1 (repeatable)")
    ap.add_argument("--mmproj", help="another mmproj file of the bundle folder (default: bundle_info.json)")
    ap.add_argument("--server-bin", type=Path,
                    help="another llama-server build (path from the bundle folder), pushed under its own name; "
                         "the name must contain llama-server")
    ap.add_argument("--tag", default="", help="suffix of the results folder, e.g. nockpt")
    a = ap.parse_args()
    pb.INFO.update(json.loads((HERE / "bundle_info.json").read_text()))
    model_key = a.model or next(iter(pb.INFO["models"]))
    model, mmproj = pb.INFO["models"][model_key], a.mmproj or pb.INFO["mmproj"]
    template = pb.INFO.get("template", "smolvlm.jinja")
    binary = a.server_bin.name if a.server_bin else f"llama-server-{a.backend}"
    local_bin = HERE / a.server_bin if a.server_bin else HERE / pb.INFO["android_bin"][a.backend]
    if "llama-server" not in binary:
        sys.exit("--server-bin: the file name must contain llama-server (used to stop it)")
    ngl = a.ngl if a.ngl is not None else (99 if a.backend == "vulkan" else None)
    phone = Phone(a.adb, a.serial, a.remote)

    if a.push:
        phone.shell(f"mkdir -p {a.remote}")
        for local, name in ((HERE / model, model), (HERE / mmproj, mmproj), (HERE / template, template),
                            (local_bin, binary)):
            phone.push(local, name)
        phone.shell(f"chmod 755 {a.remote}/{binary}")
    for name, local in ((model, HERE / model), (mmproj, HERE / mmproj), (binary, local_bin)):
        if phone.size(name) != local.stat().st_size:
            sys.exit(f"{a.remote}/{name} is missing or differs from the bundle: run with --push")

    rows = [json.loads(line) for line in open(HERE / "manifest.jsonl")][: a.n]
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    out_dir = HERE / "results" / "phone" / f"{stamp}_{model_key}_{a.backend}_t{a.threads}{'_' + a.tag if a.tag else ''}"
    out_dir.mkdir(parents=True)
    args = pb.server_args(a.threads, ngl) + shlex.split(a.server_extra)
    env = " ".join(shlex.quote(e) for e in a.env)
    info = {"started_utc": stamp, "model": model, "mmproj": mmproj, "mode": "server (adb)", "backend": a.backend,
            "threads": a.threads, "ngl": ngl, "warmup": a.warmup, "n": len(rows), "label": a.label,
            "server_cmd": f"{env + ' ' if env else ''}./{binary} -m {model} --mmproj {mmproj} {' '.join(args)}", "bundle": pb.INFO,
            "device_before": phone.state()}

    phone.stop_servers()
    log = f"{a.remote}/server.log"
    phone.shell(f"cd {a.remote} && rm -f server.log && (nohup {'env ' + env + ' ' if env else ''}./{binary} -m {model} --mmproj {mmproj} "
                f"{' '.join(args)} --host 127.0.0.1 --port {a.port} > server.log 2>&1 &)", timeout=30)
    phone.run("forward", f"tcp:{a.port}", f"tcp:{a.port}")
    try:
        t0 = time.perf_counter()
        while True:
            text = phone.shell(f"cat {log}", check=False)
            if "couldn't bind" in text or not phone.servers():
                sys.exit(f"llama-server did not start on the phone:\n{text[-1500:]}")
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{a.port}/health", timeout=2) as r:
                    if r.status == 200:
                        break
            except OSError:
                pass
            if time.perf_counter() - t0 > 900:
                sys.exit("llama-server did not answer within 15 min")
            time.sleep(1)
        info["server_start_s"] = round(time.perf_counter() - t0, 3)  # model + mmproj loaded, /health OK
        print(f"llama-server ({a.backend}) ready in {info['server_start_s']:.1f} s", flush=True)
        for _ in range(a.warmup):
            pb.ask_server(a.port, HERE / rows[0]["file"], a.timeout)

        done = []
        with open(out_dir / "predictions.jsonl", "w") as f:
            for i, r in enumerate(rows):
                offset = phone.size("server.log")
                t1 = time.perf_counter()
                raw, timings = pb.ask_server(a.port, HERE / r["file"], a.timeout)
                wall_ms = 1000 * (time.perf_counter() - t1)
                timings |= pb.parse_server_log(phone.shell(f"tail -c +{offset + 1} {log}", check=False))
                pb.add_text_prefill(timings)
                row = {"id": r["id"], "image": r["file"], "target": r["fen"], "raw": raw,
                       "wall_ms": round(wall_ms, 1), **timings}
                f.write(json.dumps(row) + "\n")
                f.flush()
                done.append(row | pb.quick_score(raw, r["fen"]))
                step = " ".join(f"{k.removesuffix('_ms')} {timings[k] / 1000:.1f} s" for k in
                                ("image_encode_ms", "image_decode_ms", "text_prefill_ms", "predicted_ms") if k in timings)
                print(f"{i + 1}/{len(rows)} {wall_ms / 1000:.1f} s ({step})  {raw.strip()[:60]}", flush=True)
        summary = pb.summarize(done)
        (out_dir / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
        print(json.dumps(summary), flush=True)
    finally:
        phone.run("pull", log, str(out_dir / "llama.log"), check=False)
        phone.stop_servers()
        phone.run("forward", "--remove", f"tcp:{a.port}", check=False)
        info["device_after"] = phone.state()
        info["finished_utc"] = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
        (out_dir / "run_info.json").write_text(json.dumps(info, indent=1) + "\n")
    print("results in", out_dir)


if __name__ == "__main__":
    main()
