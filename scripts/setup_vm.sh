#!/usr/bin/env bash
# One-shot setup on the GPU VM: env + dataset from Google Drive (rclone remote "gdrive").
set -euo pipefail
DATA=${DATA:-$HOME/data/image2fen}
command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"
[ -d "$HOME/venvs/image2fen" ] || uv venv -p 3.12 "$HOME/venvs/image2fen"
source "$HOME/venvs/image2fen/bin/activate"
ROOT=$(cd "$(dirname "$0")/.." && pwd)
uv pip install -r "$ROOT/requirements-lock.txt"   # exact versions, see pyproject.toml for the direct ones
uv pip install --no-deps -e "$ROOT"
mkdir -p "$DATA/raw"
rclone copy gdrive:Image2FEN/chess-positions.zip "$DATA/raw" --progress
python "$ROOT/scripts/prepare_data.py" --data-dir "$DATA"
nvidia-smi --query-gpu=name,memory.total --format=csv
