#!/bin/bash
# Unsloth vs plain HF (transformers+PEFT+TRL) comparison, queued after the Gemma QAT run.
cd ~/Projects/Image2FEN; P=~/venvs/image2fen/bin/python; D=~/data/image2fen
while kill -0 14688 2>/dev/null; do sleep 30; done
$P scripts/train_hf.py configs/smolvlm_256m.yaml --data-dir $D --limit 10000 --eval-steps 25 --eval-n 200 > logs/hf_lora_smolvlm_256m.log 2>&1
echo "hf_lora_smolvlm $?" >> logs/hf_compare.status
$P scripts/train_hf.py configs/smolvlm_256m.yaml --data-dir $D --limit 10000 --eval-steps 25 --eval-n 200 --full --lr 3e-5 > logs/hf_full_smolvlm_256m.log 2>&1
echo "hf_full_smolvlm $?" >> logs/hf_compare.status
# Gemma: use the QAT base as reference if it is within 1 pt of the original (val exact 97.2 %)
QAT=$(grep -oE "^val \{'exact': [0-9.]+" logs/run10k_eval_gemma4_e2b_qat.log | grep -oE "[0-9.]+$")
CFG=configs/gemma4_e2b.yaml; python3 -c "import sys; sys.exit(0 if float('${QAT:-0}') >= 0.962 else 1)" && CFG=configs/gemma4_e2b_qat.yaml
echo "gemma base for HF run: $CFG (QAT val exact $QAT)" >> logs/hf_compare.status
$P scripts/train_hf.py $CFG --data-dir $D --limit 10000 --eval-steps 25 --eval-n 200 > logs/hf_qlora_gemma4_e2b.log 2>&1
echo "hf_qlora_gemma $?" >> logs/hf_compare.status
for f in logs/hf_*.log logs/hf_compare.status logs/run10k_eval_gemma4_e2b_qat.log; do rclone copy $f gdrive:Image2FEN/logs 2>/dev/null; done
