#!/bin/bash
# Gemma 0759 Q4_K_M imatrix ple4 on val50 with a smaller image-token budget, no retraining.
# Same conditions as eval_quants_4threads.sh (VM CPU, 4 threads, llama-mtmd-cli, model reloaded per image),
# plus -lv 4 so that eval_gguf.py records encoder / image decode / prompt / generation times.
# llama.cpp argument -> tokens for a 448 px square board (grid side = ceil(sqrt(min)) or floor(sqrt(max)), x 48 px):
#   256 -> 16x16 = 256 (HF max_soft_tokens 280, used at training)
#   120 -> 11x11 = 121 (HF max_soft_tokens 140; 140 in llama.cpp would give 12x12 = 144)
#    70 ->  8x8  =  64 (HF max_soft_tokens 70)
cd "$(dirname "$0")/.."; P=~/venvs/image2fen/bin/python
G=${GGUF_DIR:-outputs/gemma4-e2b-fen_20261109-0759/gguf}; N=${NAME:-gemma4-e2b-fen0759}; M=${MODEL:-$G/$N-q4_k_m-imat-ple4.gguf}
TAG=${TAG:-gemma0759_ple4}  # other run: GGUF_DIR=... NAME=... MODEL=... MMPROJ=... TAG=... BUDGETS=...
for b in ${BUDGETS:-256 120 70}; do
  out=logs/budget_${TAG}_img${b}_val50
  [ -f $out.log ] && grep -q RESULT $out.log && { echo "skip $b"; continue; }
  echo "== img$b $(date -u +%H:%M:%S) load $(cut -d" " -f1 /proc/loadavg)"
  $P scripts/eval_gguf.py $M ${MMPROJ:-$G/mmproj-$N-q8_0.gguf} --config configs/gemma4_e2b.yaml \
    --template configs/gemma4_nothink.jinja --n 50 --threads 4 \
    --extra "--image-min-tokens $b --image-max-tokens $b -lv 4" --out $out.jsonl > $out.log 2>&1
  grep RESULT $out.log | cut -c1-400
done
echo BUDGET_DONE $(date -u +%H:%M)
