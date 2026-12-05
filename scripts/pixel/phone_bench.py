"""Latency and output of llama.cpp on a phone (Termux), on the images of a bundle. Standard library only.

  python phone_bench.py --threads 4                 # server mode: the model is loaded once
  python phone_bench.py --threads 4 --mode cli      # one llama-mtmd-cli run per image, like eval_gguf.py

Run it from the bundle folder (scripts/pixel/make_pixel_bundle.sh). It writes, in results/<run>/:
- predictions.jsonl: one line per image, raw output, target and timings;
- run_info.json: settings, model load time, device, battery and temperature when they can be read.
- summary.json: median and p90 of each step, and a quick exact / per-square check.
The official FEN scores are computed later on the VM (scripts/pixel/compare_phone_vm.py), with the same
code as the VM evaluation. Same prompt, template, greedy decoding and token limit as scripts/eval_gguf.py;
the images are already resized.

Optional keys of bundle_info.json (older SmolVLM bundles have none of them, and behave as before):
template (default smolvlm.jinja), server_args and cli_args (extra llama.cpp arguments, e.g. Gemma 4:
--image-min-tokens 256 --image-max-tokens 256), server_log_verbosity (4 makes llama-server log the image
steps, which gives image_encode_ms and image_decode_ms per image).
"""
from __future__ import annotations

import argparse
import base64
import json
import os
import platform
import re
import socket
import statistics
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


# llama-server log at verbosity 4: "<min>.<s>.<ms>.<us> I slot encode_mtmd_: ... encoding mtmd batch",
# then "decoding image batch 1/1" once the vision encoder is done, then "image decoded (batch 1/1) in X ms"
# once the image embeddings went through the language model.
_TS = r"^(\d+)\.(\d+)\.(\d+)\.(\d+) "


def _seconds(m: re.Match) -> float:
    return int(m.group(1)) * 60 + int(m.group(2)) + int(m.group(3)) / 1e3 + int(m.group(4)) / 1e6


def parse_server_log(log: str) -> dict:
    """Image steps of one request, from the part of the llama-server log it wrote (verbosity 4).
    image_encode_ms: vision encoder (mmproj); image_decode_ms: image tokens through the language model."""
    out = {}
    start = [_seconds(m) for m in re.finditer(_TS + r".*encoding mtmd batch", log, re.M)]
    done = [_seconds(m) for m in re.finditer(_TS + r".*decoding image batch 1/", log, re.M)]
    if start and done and done[-1] >= start[-1]:
        out["image_encode_ms"] = round(1000 * (done[-1] - start[-1]), 1)
    decoded = [float(x) for x in re.findall(r"image decoded \(batch \d+/\d+\) in ([0-9.]+) ms", log)]
    if decoded:
        out["image_decode_ms"] = sum(decoded)
    return out


def add_text_prefill(t: dict) -> dict:
    """prompt_ms of llama-server covers the image (encoder + decode) and the text tokens."""
    if all(k in t for k in ("prompt_ms", "image_encode_ms", "image_decode_ms")):
        t["text_prefill_ms"] = round(t["prompt_ms"] - t["image_encode_ms"] - t["image_decode_ms"], 1)
    return t


# Quick check only, standard library (official scores: compare_phone_vm.py on the VM, same as gguf.py).
_RANKS_RE = re.compile(r"(?<![\w./-])[pnbrqkPNBRQK1-8]+(?:/[pnbrqkPNBRQK1-8]*)+(?![\w.-])")


def _grid(board: str):
    ranks = board.split("/")
    rows = []
    for r in ranks:
        row = "".join("." * int(c) if c.isdigit() else c for c in r)
        if len(row) != 8:
            return None
        rows.append(row)
    return rows if len(rows) == 8 else None


def quick_score(raw: str, target: str) -> dict:
    found = [m.group(0) for m in _RANKS_RE.finditer(raw)]
    pred = max(enumerate(found), key=lambda x: (x[1].count("/"), x[0]))[1] if found else ""
    pg, tg = _grid(pred), _grid(target)
    if pg is None or tg is None:
        return {"pred": pred, "exact": 0.0, "squares": 0.0}
    ok = sum(p == t for pr, tr in zip(pg, tg) for p, t in zip(pr, tr))
    return {"pred": pred, "exact": float(pg == tg), "squares": ok / 64}


def summarize(rows: list) -> dict:
    """Median and p90 of each timing over the images, plus the quick exact / per-square check."""
    def p90(v):
        v = sorted(v)
        return v[min(len(v) - 1, int(round(0.9 * (len(v) - 1))))]
    out = {"n": len(rows)}
    keys = ("wall_ms", "image_encode_ms", "image_decode_ms", "text_prefill_ms", "prompt_ms", "predicted_ms",
            "predicted_tokens", "prompt_tokens", "predicted_per_second")
    for k in keys:
        v = [r[k] for r in rows if k in r]
        if v:
            out[k] = {"median": round(statistics.median(v), 1), "p90": round(p90(v), 1)}
    if rows and "exact" in rows[0]:
        out["exact"] = sum(r["exact"] for r in rows) / len(rows)
        out["squares"] = sum(r["squares"] for r in rows) / len(rows)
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


def server_args(threads: int, ngl: int | None = None) -> list:
    """llama-server arguments after the binary, model and mmproj (also used by phone_bench_adb.py)."""
    args = ["--jinja", "--chat-template-file", INFO.get("template", "smolvlm.jinja"), "-t", str(threads),
            "-c", "4096", "-np", "1", "--no-cache-prompt", *INFO.get("server_args", [])]
    if INFO.get("server_log_verbosity") is not None:
        args += ["-lv", str(INFO["server_log_verbosity"])]
    if ngl is not None:
        args += ["-ngl", str(ngl)]
    return args


def start_server(bin_dir: Path, model: Path, mmproj: Path, threads: int, log, ngl: int | None = None) -> tuple:
    port = free_port()
    args = server_args(threads, ngl)
    args[args.index("--chat-template-file") + 1] = str(HERE / INFO.get("template", "smolvlm.jinja"))
    cmd = [str(bin_dir / "llama-server"), "-m", str(model), "--mmproj", str(mmproj), *args,
           "--host", "127.0.0.1", "--port", str(port)]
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


def ask_server(port: int, image: Path, timeout: float, host: str = "127.0.0.1") -> tuple:
    data = base64.b64encode(image.read_bytes()).decode()
    payload = {
        "messages": [{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{data}"}},
            {"type": "text", "text": INFO["prompt"]}]}],
        "max_tokens": INFO["max_new_tokens"], "temperature": 0, "top_k": 1, "cache_prompt": False,
    }
    r = post(f"http://{host}:{port}/v1/chat/completions", payload, timeout)
    return r["choices"][0]["message"]["content"], server_timings(r)


def ask_cli(bin_dir: Path, model: Path, mmproj: Path, image: Path, threads: int, timeout: float) -> tuple:
    """Same command as image2fen.gguf.build_command (scripts/eval_gguf.py), plus --perf for the timings,
    which does not change the output."""
    cmd = [str(bin_dir / "llama-mtmd-cli"), "-m", str(model), "--mmproj", str(mmproj), "--image", str(image),
           "-p", INFO["prompt"], "--temp", "0", "-n", str(INFO["max_new_tokens"]), "-t", str(threads),
           "--perf", "--jinja", "--chat-template", (HERE / INFO.get("template", "smolvlm.jinja")).read_text(),
           *INFO.get("cli_args", [])]
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    if p.returncode != 0:
        raise RuntimeError(f"llama-mtmd-cli failed ({p.returncode}): {p.stderr[-1500:]}")
    return p.stdout, parse_cli_log(p.stderr)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", help="a key of bundle_info.json models (default: q4_k_m, else the first one)")
    ap.add_argument("--mode", default="server", choices=["server", "cli"])
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--n", type=int, help="first n images only (test)")
    ap.add_argument("--bin-dir", type=Path, default=Path(os.environ.get("LLAMA_BIN", Path.home() / "llama.cpp/build/bin")))
    ap.add_argument("--label", default="", help="free text kept in run_info.json, e.g. 'airplane mode, 80 %%'")
    ap.add_argument("--timeout", type=float, default=600, help="seconds per image")
    ap.add_argument("--warmup", type=int, default=0, help="server mode: requests on the first image, not recorded")
    ap.add_argument("--ngl", type=int, help="layers on the GPU (-ngl), for a GPU build of llama-server")
    a = ap.parse_args()
    INFO.update(json.loads((HERE / "bundle_info.json").read_text()))
    if a.model is None:
        a.model = "q4_k_m" if "q4_k_m" in INFO["models"] else next(iter(INFO["models"]))

    if a.model not in INFO["models"]:
        ap.error(f"--model must be one of {sorted(INFO['models'])} (bundle_info.json)")
    model, mmproj = HERE / INFO["models"][a.model], HERE / INFO["mmproj"]
    rows = [json.loads(line) for line in open(HERE / "manifest.jsonl")][: a.n]
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    out_dir = HERE / "results" / f"{stamp}_{a.model}_{a.mode}_t{a.threads}{'' if a.ngl is None else f'_ngl{a.ngl}'}"
    out_dir.mkdir(parents=True)
    info = {"started_utc": stamp, "model": INFO["models"][a.model], "mmproj": INFO["mmproj"], "mode": a.mode,
            "threads": a.threads, "ngl": a.ngl, "warmup": a.warmup, "n": len(rows), "label": a.label,
            "bundle": INFO, "device_before": device_state()}
    server, log = None, open(out_dir / "llama.log", "w")
    try:
        if a.mode == "server":
            server, port, load_s = start_server(a.bin_dir, model, mmproj, a.threads, log, a.ngl)
            info["server_start_s"] = round(load_s, 3)  # until /health answers: model + mmproj loaded
            print(f"llama-server ready in {load_s:.1f} s", flush=True)
            for _ in range(a.warmup):
                ask_server(port, HERE / rows[0]["file"], a.timeout)
        done = []
        with open(out_dir / "predictions.jsonl", "w") as f:
            for i, r in enumerate(rows):
                image = HERE / r["file"]
                offset = (out_dir / "llama.log").stat().st_size
                t0 = time.perf_counter()
                if a.mode == "server":
                    raw, timings = ask_server(port, image, a.timeout)
                else:
                    raw, timings = ask_cli(a.bin_dir, model, mmproj, image, a.threads, a.timeout)
                wall_ms = 1000 * (time.perf_counter() - t0)
                if a.mode == "server":
                    log.flush()
                    with open(out_dir / "llama.log", errors="replace") as lf:
                        lf.seek(offset)
                        timings |= parse_server_log(lf.read())
                    add_text_prefill(timings)
                row = {"id": r["id"], "image": r["file"], "target": r["fen"], "raw": raw,
                       "wall_ms": round(wall_ms, 1), **timings}
                f.write(json.dumps(row) + "\n")
                f.flush()
                done.append(row | quick_score(raw, r["fen"]))
                print(f"{i + 1}/{len(rows)} {wall_ms / 1000:.1f} s  {raw.strip()[:60]}", flush=True)
        summary = summarize(done)
        (out_dir / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
        print(json.dumps(summary), flush=True)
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
