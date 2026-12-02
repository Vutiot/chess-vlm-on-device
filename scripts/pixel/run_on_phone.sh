#!/usr/bin/env sh
# Termux, from the bundle folder: checks the files, then runs phone_bench.py with your arguments.
#   sh run_on_phone.sh --threads 4                    # Q4_K_M, model loaded once (llama-server)
#   sh run_on_phone.sh --threads 4 --mode cli         # one llama-mtmd-cli run per image
#   sh run_on_phone.sh --model q8_0 --threads 4       # if the bundle has Q8_0
# LLAMA_BIN: folder with llama-server and llama-mtmd-cli (default ~/llama.cpp/build/bin).
cd "$(dirname "$0")" || exit 1
sha256sum -c --quiet SHA256SUMS || { echo "bundle files do not match SHA256SUMS: copy it again" >&2; exit 1; }
PY=$(command -v python || command -v python3) || { echo "python not found: pkg install python" >&2; exit 1; }
exec "$PY" phone_bench.py "$@"
