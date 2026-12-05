#!/bin/bash
# Run 0759, Q4_K_M imatrix ple4 with a smaller token embedding (tied with the output head: 262144 x 1536,
# read at every generated token): --token-embedding-type q6_K and q4_K, same imatrix and options as
# logs/gemma_ple4.sh otherwise. Step "quant" (CPU, low priority) can run any time; step "eval" (val50,
# VM CPU, 4 threads, 256 image tokens) only when nothing else runs on the CPU.
#   scripts/gemma_tokembd_quants.sh quant ; scripts/gemma_tokembd_quants.sh eval
set -e
cd "$(dirname "$0")/.."; P=~/venvs/image2fen/bin/python; L=~/llama.cpp; export PYTHONPATH=$L/gguf-py
O=outputs/gemma4-e2b-fen_20261109-0759; G=$O/gguf; N=gemma4-e2b-fen0759
if [ "$1" = quant ]; then
  [ -f $G/$N-bf16.gguf ] || nice -n 19 $P $L/convert_hf_to_gguf.py $O/merged_bf16 --outtype bf16 --outfile $G/$N-bf16.gguf
  for t in q6_K q4_K; do
    f=$G/$N-q4_k_m-imat-ple4-te${t,,}.gguf
    [ -f $f ] || nice -n 19 $L/build/bin/llama-quantize --imatrix $G/imatrix-$N.gguf --token-embedding-type $t \
      --output-tensor-type q8_0 --tensor-type per_layer_token_embd=q4_K $G/$N-bf16.gguf $f Q4_K_M 4 > logs/quant_${N}_ple4_te${t,,}.log 2>&1
    ls -la $f; sha256sum $f
  done
fi
if [ "$1" = eval ]; then
  for t in q6_k q4_k; do
    MODEL=$G/$N-q4_k_m-imat-ple4-te$t.gguf TAG=gemma0759_ple4_te$t BUDGETS=256 scripts/eval_image_budget.sh
  done
fi
