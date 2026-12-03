#!/bin/bash
# Re-measure accuracy and latency of every Gemma 0759 and SmolVLM GGUF on val50, same conditions:
# VM CPU, 4 threads, scripts/eval_gguf.py (llama-mtmd-cli, model reloaded per image). CPU only, nothing deleted.
cd "$(dirname "$0")/.."; P=~/venvs/image2fen/bin/python
G=outputs/gemma4-e2b-fen_20261109-0759/gguf; N=gemma4-e2b-fen0759
S=outputs/smolvlm-256m-fen_20261109-0943/gguf; S5=outputs/smolvlm-256m-fen512_20261203-0744/gguf
run() {  # run <tag> <model> <mmproj> <config> <template> <extra> [cli]
  local tag=$1 out=logs/lat4_$1_val50
  [ -f $out.log ] && grep -q RESULT $out.log && { echo "skip $tag"; return; }
  echo "== $tag $(date -u +%H:%M:%S) load $(cut -d" " -f1 /proc/loadavg)"
  $P scripts/eval_gguf.py $2 $3 --config $4 --template $5 --n 50 --threads 4 --extra "$6" ${7:+--cli $7} --out $out.jsonl > $out.log 2>&1
  grep RESULT $out.log | cut -c1-140
}
GX="--image-min-tokens 256 --image-max-tokens 256"
for q in bf16 q4_k_m-imat q4_k_m-imat-ple4 q5_k_m-imat q6_k-imat; do
  run gemma0759_$q $G/$N-$q.gguf $G/mmproj-$N-q8_0.gguf configs/gemma4_e2b.yaml configs/gemma4_nothink.jinja "$GX"
done
for q in q4_k_m q8_0; do
  run smol1024_$q $S/smolvlm-fen-$q.gguf $S/mmproj-smolvlm-fen-q8_0.gguf configs/smolvlm_256m.yaml configs/smolvlm.jinja ""
  run smol512_$q $S5/smolvlm-fen512-$q.gguf $S5/mmproj-smolvlm-fen512-q8_0.gguf configs/smolvlm_256m_512.yaml configs/smolvlm.jinja ""
  run smol512_onepass_$q $S5/smolvlm-fen512-$q.gguf $S5/mmproj-smolvlm-fen512-q8_0.gguf configs/smolvlm_256m_512.yaml configs/smolvlm.jinja "" ~/llama.cpp-onepass/build/bin/llama-mtmd-cli
done
echo LAT4_DONE $(date -u +%H:%M)
