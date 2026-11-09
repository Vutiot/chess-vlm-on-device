#!/usr/bin/env bash
# One-shot setup on the GPU VM: env + dataset from Google Drive (rclone remote "gdrive").
set -euo pipefail
DATA=${DATA:-$HOME/data/image2fen}
command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"
[ -d "$HOME/venvs/image2fen" ] || uv venv -p 3.12 "$HOME/venvs/image2fen"
source "$HOME/venvs/image2fen/bin/activate"
uv pip install unsloth kaggle six pyyaml
mkdir -p "$DATA/raw"
rclone copy gdrive:Image2FEN/chess-positions.zip "$DATA/raw" --progress
python "$(dirname "$0")/prepare_data.py" --data-dir "$DATA"
nvidia-smi --query-gpu=name,memory.total --format=csv
