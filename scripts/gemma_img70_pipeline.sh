#!/bin/bash
# After `train.py configs/gemma4_e2b_img70.yaml --data-dir ~/data/image2fen --limit 10000` (run 0759 settings,
# max_soft_tokens 70 = 8x8 image tokens): HF test eval (GPU, n = 1000) while the CPU merges, converts and
# quantizes exactly as run 0759 (logs/gemmaA.sh, logs/gemma_ple4.sh); then val50 on the VM CPU with
# --image-min/max-tokens 70 (scripts/eval_image_budget.sh) and the Pixel bundle, both with the mmproj
# without its audio encoder (scripts/strip_mmproj_audio.py: same vision tensors, 227 MB instead of 557).
# Usage: scripts/gemma_img70_pipeline.sh outputs/gemma4-e2b-fen-img70_<stamp>
set -e
cd "$(dirname "$0")/.."
O=${1:?run dir}; P=~/venvs/image2fen/bin/python; L=~/llama.cpp; export PYTHONPATH=$L/gguf-py
G=$O/gguf; N=gemma4-e2b-fen-img70; CFG=configs/gemma4_e2b_img70.yaml
echo "== start $(date -u +%H:%M)"
while [ ! -f $O/val_metrics.json ]; do sleep 60; done   # train.py writes it last
echo "== trained $(date -u +%H:%M) $(cat $O/val_metrics.json | tr -d '\n ')"

nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader
nvidia-smi --query-compute-apps=pid,process_name --format=csv,noheader
$P scripts/evaluate.py $O/lora --config $CFG --split test --n 1000 --data-dir ~/data/image2fen \
  > logs/test_${N}.log 2>&1 &
TEST=$!

mkdir -p $G
[ -d $O/merged_bf16 ] || nice $P scripts/merge_lora_manual.py $O/lora $O/merged_bf16
[ -f $G/$N-bf16.gguf ] || nice $P $L/convert_hf_to_gguf.py $O/merged_bf16 --outtype bf16 --outfile $G/$N-bf16.gguf
[ -f $G/mmproj-$N-q8_0.gguf ] || nice $P $L/convert_hf_to_gguf.py $O/merged_bf16 --mmproj --outtype q8_0 --outfile $G/mmproj-$N-q8_0.gguf
[ -f $G/mmproj-$N-q8_0-noaudio.gguf ] || $P scripts/strip_mmproj_audio.py $G/mmproj-$N-q8_0.gguf $G/mmproj-$N-q8_0-noaudio.gguf
echo "== converted $(date -u +%H:%M)"
# same text-only calibration file as run 0759 (100 train samples, prompt + target FEN, no image)
[ -f $G/imatrix-$N.gguf ] || nice $L/build/bin/llama-imatrix -m $G/$N-bf16.gguf -f logs/imatrix_gemma0759_calib.txt \
  -o $G/imatrix-$N.gguf -c 512 -t 4 --chunks 100 > logs/imatrix_${N}.log 2>&1
[ -f $G/$N-q4_k_m-imat-ple4.gguf ] || nice $L/build/bin/llama-quantize --imatrix $G/imatrix-$N.gguf \
  --token-embedding-type q8_0 --output-tensor-type q8_0 --tensor-type per_layer_token_embd=q4_K \
  $G/$N-bf16.gguf $G/$N-q4_k_m-imat-ple4.gguf Q4_K_M 4 > logs/quant_${N}_ple4.log 2>&1
ls -la $G; sha256sum $G/$N-q4_k_m-imat-ple4.gguf $G/mmproj-$N-q8_0*.gguf
echo "== quantized $(date -u +%H:%M)"

wait $TEST; echo "== HF test $(date -u +%H:%M)"; tail -8 logs/test_${N}.log
# CPU timings only once the HF evaluation is over
GGUF_DIR=$G NAME=$N MMPROJ=$G/mmproj-$N-q8_0-noaudio.gguf TAG=${N}_ple4 BUDGETS="70" scripts/eval_image_budget.sh
$P scripts/pixel/make_pixel_bundle_gemma.py --out outputs/pixel_bundle_gemma_ple4_img70 --run $O --name $N \
  --image-tokens 70 --mmproj mmproj-$N-q8_0-noaudio.gguf --config $CFG --train-run "$(basename $O) (QLoRA, 448 px, max_soft_tokens 70 = 64 image tokens)"
echo "== ALL DONE $(date -u +%H:%M)"
