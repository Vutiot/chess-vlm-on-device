#!/bin/bash
# Gemma QLoRA without Unsloth (QAT base), after the GGUF/CPU jobs so the timing is clean.
while kill -0 25260 2>/dev/null; do sleep 60; done
cd ~/Projects/Image2FEN; P=~/venvs/image2fen/bin/python
$P scripts/train_hf.py configs/gemma4_e2b_qat.yaml --data-dir ~/data/image2fen --limit 10000 --eval-steps 25 --eval-n 200 > logs/hf_qlora_gemma4_e2b.log 2>&1
echo "hf_qlora_gemma(retry) $?" >> logs/hf_compare.status
for f in logs/hf_*.log logs/hf_compare.status logs/gguf_gemma_*; do rclone copy $f gdrive:Image2FEN/logs 2>/dev/null; done
