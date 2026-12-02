#!/usr/bin/env bash
# Build outputs/pixel_bundle/ (outside git). Arguments go to make_pixel_bundle.py, e.g. --models q4_k_m q8_0
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
exec "${PY:-$HOME/venvs/image2fen/bin/python}" "$ROOT/scripts/pixel/make_pixel_bundle.py" "$@"
