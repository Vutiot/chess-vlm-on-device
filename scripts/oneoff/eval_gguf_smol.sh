#!/bin/bash
cd ~/Projects/Image2FEN; P=~/venvs/image2fen/bin/python; G=outputs/smolvlm-256m-fen_20261109-0943/gguf
for q in q8_0 q4_k_m; do
  nice $P scripts/eval_gguf.py $G/smolvlm-fen-$q.gguf $G/mmproj-smolvlm-fen-q8_0.gguf --n 50 --out logs/gguf_smol_${q}_val50.jsonl > logs/gguf_smol_${q}_val50.log 2>&1
done
