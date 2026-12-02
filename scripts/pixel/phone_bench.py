"""Latency and output of llama.cpp on a phone (Termux), on the images of a bundle. Standard library only.

  python phone_bench.py --threads 4                 # server mode: the model is loaded once
  python phone_bench.py --threads 4 --mode cli      # one llama-mtmd-cli run per image, like eval_gguf.py

Run it from the bundle folder (scripts/pixel/make_pixel_bundle.sh). It writes, in results/<run>/:
- predictions.jsonl: one line per image, raw output, target and timings;
- run_info.json: settings, model load time, device, battery and temperature when they can be read.
The FEN is extracted later on the VM (scripts/pixel/compare_phone_vm.py), with the same code as the
VM evaluation. Same prompt, template, greedy decoding and token limit as scripts/eval_gguf.py; the
images are already resized.
"""
import argparse
import base64
import json
import os
import platform
import re
import socket
import subprocess
import sys
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
INFO: dict = {}  # bundle_info.json, read in main()

# llama.cpp log lines (stderr) used in cli mode.
_LOG_PATTERNS = {
    "load_ms": r"load time\s*=\s*([0-9.]+) ms",
    "prompt_ms": r"prompt eval time\s*=\s*([0-9.]+) ms",
    "prompt_tokens": r"prompt eval time\s*=\s*[0-9.]+ ms /\s*(\d+) tokens",
    "predicted_ms": r"\beval time\s*=\s*([0-9.]+) ms /\s*\d+ runs",
    "predicted_tokens": r"\beval time\s*=\s*[0-9.]+ ms /\s*(\d+) runs",
}


def parse_cli_log(log: str) -> dict:
    """Timings printed by llama-mtmd-cli with --perf. Image encoding and decoding are summed over the
    tiles (llama.cpp logs one line per batch of tiles)."""
    out = {}
    for key, pattern in _LOG_PATTERNS.items():
        m = re.findall(pattern, log)
        if m:
            out[key] = float(m[-1]) if key.endswith("_ms") else int(m[-1])
    encoded = [float(x) for x in re.findall(r"(?:slice encoded in|mtmd batch encoding done in) ([0-9.]+) ms", log)]
    decoded = [float(x) for x in re.findall(r"decoded \(batch \d+/\d+\) in ([0-9.]+) ms", log)]
    if encoded:
        out["image_encode_ms"] = sum(encoded)
    if decoded:
        out["image_decode_ms"] = sum(decoded)
    if out.get("predicted_ms") and out.get("predicted_tokens"):
        out["predicted_per_second"] = 1000 * out["predicted_tokens"] / out["predicted_ms"]
    return out


def server_timings(response: dict) -> dict:
    """llama-server's own timings. Its prompt time includes the image."""
    t = response.get("timings") or {}
    names = {"prompt_ms": "prompt_ms", "prompt_n": "prompt_tokens", "predicted_ms": "predicted_ms",
             "predicted_n": "predicted_tokens", "predicted_per_second": "predicted_per_second"}
    return {new: t[old] for old, new in names.items() if old in t}


def device_state() -> dict:
    """What can be read without root. Missing values are left out."""
    state = {"platform": platform.platform(), "machine": platform.machine()}
    for key, prop in (("model", "ro.product.model"), ("android", "ro.build.version.release")):
        try:
            state[key] = subprocess.run(["getprop", prop], capture_output=True, text=True, timeout=5).stdout.strip()
        except (OSError, subprocess.SubprocessError):
            pass
    try:  # Termux:API app and package (pkg install termux-api)
        state["battery"] = json.loads(subprocess.run(["termux-battery-status"], capture_output=True,
                                                     text=True, timeout=10).stdout)
    except (OSError, subprocess.SubprocessError, ValueError):
        pass
    temps = {}
    for zone in sorted(Path("/sys/class/thermal").glob("thermal_zone*")):
        try:
            temps[(zone / "type").read_text().strip()] = int((zone / "temp").read_text()) / 1000
        except (OSError, ValueError):
            continue
    if temps:
        state["thermal_c"] = temps
    return state


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def post(url: str, payload: dict, timeout: float) -> dict:
    req = urllib.request.Request(url, json.dumps(payload).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def start_server(bin_dir: Path, model: Path, mmproj: Path, threads: int, log) -> tuple:
    port = free_port()
    cmd = [str(bin_dir / "llama-server"), "-m", str(model), "--mmproj", str(mmproj), "--jinja",
           "--chat-template-file", str(HERE / "smolvlm.jinja"), "-t", str(threads), "-c", "4096",
           "-np", "1", "--no-cache-prompt", "--host", "127.0.0.1", "--port", str(port)]
    t0 = time.perf_counter()
    proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)
    while True:
        if proc.poll() is not None:
            sys.exit(f"llama-server stopped (code {proc.returncode}), see {log.name}")
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as r:
                if r.status == 200:
                    return proc, port, time.perf_counter() - t0
        except OSError:
            pass
        if time.perf_counter() - t0 > 600:
            proc.terminate()
            sys.exit("llama-server did not start within 10 min")
        time.sleep(0.2)


def ask_server(port: int, image: Path, timeout: float) -> tuple:
    data = base64.b64encode(image.read_bytes()).decode()
    payload = {
        "messages": [{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{data}"}},
            {"type": "text", "text": INFO["prompt"]}]}],
        "max_tokens": INFO["max_new_tokens"], "temperature": 0, "top_k": 1, "cache_prompt": False,
    }
    r = post(f"http://127.0.0.1:{port}/v1/chat/completions", payload, timeout)
    return r["choices"][0]["message"]["content"], server_timings(r)


def ask_cli(bin_dir: Path, model: Path, mmproj: Path, image: Path, threads: int, timeout: float) -> tuple:
    """Same command as image2fen.gguf.build_command (scripts/eval_gguf.py), plus --perf for the timings,
    which does not change the output."""
    cmd = [str(bin_dir / "llama-mtmd-cli"), "-m", str(model), "--mmproj", str(mmproj), "--image", str(image),
           "-p", INFO["prompt"], "--temp", "0", "-n", str(INFO["max_new_tokens"]), "-t", str(threads),
           "--perf", "--jinja", "--chat-template", (HERE / "smolvlm.jinja").read_text()]
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    if p.returncode != 0:
        raise RuntimeError(f"llama-mtmd-cli failed ({p.returncode}): {p.stderr[-1500:]}")
    return p.stdout, parse_cli_log(p.stderr)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="q4_k_m", help="a key of bundle_info.json models: q4_k_m, q8_0")
    ap.add_argument("--mode", default="server", choices=["server", "cli"])
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--n", type=int, help="first n images only (test)")
    ap.add_argument("--bin-dir", type=Path, default=Path(os.environ.get("LLAMA_BIN", Path.home() / "llama.cpp/build/bin")))
    ap.add_argument("--label", default="", help="free text kept in run_info.json, e.g. 'airplane mode, 80 %%'")
    ap.add_argument("--timeout", type=float, default=600, help="seconds per image")
    a = ap.parse_args()
    INFO.update(json.loads((HERE / "bundle_info.json").read_text()))

    if a.model not in INFO["models"]:
        ap.error(f"--model must be one of {sorted(INFO['models'])} (bundle_info.json)")
    model, mmproj = HERE / INFO["models"][a.model], HERE / INFO["mmproj"]
    rows = [json.loads(line) for line in open(HERE / "manifest.jsonl")][: a.n]
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    out_dir = HERE / "results" / f"{stamp}_{a.model}_{a.mode}_t{a.threads}"
    out_dir.mkdir(parents=True)
    info = {"started_utc": stamp, "model": INFO["models"][a.model], "mmproj": INFO["mmproj"], "mode": a.mode,
            "threads": a.threads, "n": len(rows), "label": a.label, "bundle": INFO, "device_before": device_state()}
    server, log = None, open(out_dir / "llama.log", "w")
    try:
        if a.mode == "server":
            server, port, load_s = start_server(a.bin_dir, model, mmproj, a.threads, log)
            info["server_start_s"] = round(load_s, 3)  # until /health answers: model + mmproj loaded
            print(f"llama-server ready in {load_s:.1f} s", flush=True)
        with open(out_dir / "predictions.jsonl", "w") as f:
            for i, r in enumerate(rows):
                image = HERE / r["file"]
                t0 = time.perf_counter()
                if a.mode == "server":
                    raw, timings = ask_server(port, image, a.timeout)
                else:
                    raw, timings = ask_cli(a.bin_dir, model, mmproj, image, a.threads, a.timeout)
                wall_ms = 1000 * (time.perf_counter() - t0)
                f.write(json.dumps({"id": r["id"], "image": r["file"], "target": r["fen"], "raw": raw,
                                    "wall_ms": round(wall_ms, 1), **timings}) + "\n")
                f.flush()
                print(f"{i + 1}/{len(rows)} {wall_ms / 1000:.1f} s  {raw.strip()[:60]}", flush=True)
    finally:
        if server:
            server.terminate()
            try:
                server.wait(timeout=30)
            except subprocess.TimeoutExpired:
                server.kill()
        log.close()
        info["device_after"] = device_state()
        info["finished_utc"] = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
        (out_dir / "run_info.json").write_text(json.dumps(info, indent=1) + "\n")
    print("results in", out_dir)


if __name__ == "__main__":
    main()
