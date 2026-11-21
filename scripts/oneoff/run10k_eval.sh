#!/bin/bash
# Re-run the 10k Kaggle runs with a periodic val loss (train/eval curves).
cd "$(dirname "$0")/.." && PY=~/venvs/image2fen/bin/python
for m in smolvlm_256m gemma4_e2b; do
  $PY scripts/train.py configs/$m.yaml --data-dir ~/data/image2fen --limit 10000 --eval-steps 25 --eval-n 200 \
     > logs/run10k_eval_$m.log 2>&1; echo "$m exit $?" >> logs/run10k_eval.status
  rclone copy logs/run10k_eval_$m.log gdrive:Image2FEN/logs 2>/dev/null
done
