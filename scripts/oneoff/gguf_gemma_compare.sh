#!/bin/bash
# GGUF eval (50 val, CPU) of Gemma 4 E2B QAT vs original, LLM q8_0 / q4_0, mmproj q8_0.
# Wait for the GPU comparison queue (CPU work would bias its timings), then redo HF SmolVLM LoRA
# cleanly (the first one overlapped with GGUF export work on the CPU).
while kill -0 16398 2>/dev/null; do sleep 60; done
cd ~/Projects/Image2FEN; P=~/venvs/image2fen/bin/python; export PYTHONPATH=~/llama.cpp/gguf-py
$P scripts/train_hf.py configs/smolvlm_256m.yaml --data-dir ~/data/image2fen --limit 10000 --eval-steps 25 --eval-n 200 > logs/hf_lora_smolvlm_256m_clean.log 2>&1
echo "hf_lora_smolvlm_clean $?" >> logs/hf_compare.status
O=outputs/gemma4-e2b-fen_20261120-1447
if [ ! -f $O/gguf/gemma4-e2b-fen-q4_0.gguf ]; then
  nice $P scripts/merge_lora_manual.py $O/lora $O/merged_bf16 > logs/merge_gemma_orig.log 2>&1
  mkdir -p $O/gguf
  nice $P ~/llama.cpp/convert_hf_to_gguf.py $O/merged_bf16 --outtype bf16 --outfile $O/gguf/gemma4-e2b-fen-bf16.gguf >> logs/merge_gemma_orig.log 2>&1
  nice $P ~/llama.cpp/convert_hf_to_gguf.py $O/merged_bf16 --mmproj --outtype q8_0 --outfile $O/gguf/mmproj-gemma4-e2b-fen-q8_0.gguf >> logs/merge_gemma_orig.log 2>&1
  for q in Q8_0 Q4_0; do nice ~/llama.cpp/build/bin/llama-quantize $O/gguf/gemma4-e2b-fen-bf16.gguf $O/gguf/gemma4-e2b-fen-${q,,}.gguf $q 2 >> logs/merge_gemma_orig.log 2>&1; done
  rm -rf $O/merged_bf16
fi
for run in qat orig; do
  if [ $run = qat ]; then G=outputs/gemma4-e2b-qat-fen_20261120-1742/gguf; N=gemma4-e2b-qat-fen; else G=$O/gguf; N=gemma4-e2b-fen; fi
  for q in q8_0 q4_0; do
    nice $P scripts/eval_gguf.py $G/$N-$q.gguf $G/mmproj-$N-q8_0.gguf --n 50 --template configs/gemma4_nothink.jinja \
      --extra "--image-min-tokens 256 --image-max-tokens 256" --out logs/gguf_gemma_${run}_${q}_val50.jsonl > logs/gguf_gemma_${run}_${q}_val50.log 2>&1
  done
done
