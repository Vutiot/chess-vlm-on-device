#!/bin/bash
# Peak VRAM of the Unsloth runs (not recorded at the time): 30 steps each, same configs.
while kill -0 30572 2>/dev/null; do sleep 60; done
cd ~/Projects/Image2FEN; P=~/venvs/image2fen/bin/python; S=/tmp/claude-1000/-home-ubuntu-MM-UAV/c773ee76-4a14-5b8d-a496-d9ea3189ed6f/scratchpad/vram
for c in smolvlm_256m gemma4_e2b_qat; do
  $P scripts/train.py configs/$c.yaml --data-dir ~/data/image2fen --limit 10000 --max-steps 30 --out-dir $S > logs/vram_unsloth_$c.log 2>&1
done
