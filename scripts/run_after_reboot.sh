#!/usr/bin/env bash
# Run AFTER the VM has rebooted, when nothing else is running. NOT RUN YET.
#   scripts/run_after_reboot.sh --dry-run   # show the checks and the commands, run and write nothing
#   nohup scripts/run_after_reboot.sh > logs/run_after_reboot.log 2>&1 &
#
# 1. Copy the SmolVLM mmproj and set its image size to 1024 px (the original is not changed).
# 2. Evaluate GGUF files again on Kaggle val, n = 50, on the CPU: SmolVLM Q8_0 (old and new mmproj),
#    Gemma QAT Q4_0 and original Gemma Q4_0.
# 3. Train and evaluate the 64-square CNN on the GPU.
#
# Reports: results/eval/<name>/. A step that has already finished is skipped, so the script can be run
# again. If a step fails, the next ones still run, except that the new SmolVLM evaluation needs step 1;
# the exit code is then 1. Nothing is pushed, committed or deleted, except its own temporary file.
#
# Disk: about 0.2 GB (mmproj copy: 104 MB; CNN: about 1.2 MB; reports, predictions and logs: a few MB).
# The script asks for 5 GB free, as a margin.
# Time: the old runs took 39 s per image for SmolVLM Q8_0 and 15-16 s for Gemma Q4_0, so about 1 h 30 in
# all for step 2 if nothing changes (less if the 1024 px mmproj is faster, as expected). Step 3: not
# measured.
set -uo pipefail

DRY_RUN=0
case "${1:-}" in
  "") ;;
  --dry-run) DRY_RUN=1 ;;
  *) echo "usage: $0 [--dry-run]" >&2; exit 2 ;;
esac

cd "$(dirname "$0")/.." || exit 1
PY=${PY:-$HOME/venvs/image2fen/bin/python}
LLAMA=${LLAMA:-$HOME/llama.cpp}
MIN_FREE_GB=5
# The VM had a stuck CPU on 2026-12-01: only start if it has booted since this time.
NOT_BEFORE=${NOT_BEFORE:-2026-12-01 02:15:00 UTC}
EVAL=results/eval
SMOL=outputs/smolvlm-256m-fen_20261109-0943/gguf
QAT=outputs/gemma4-e2b-qat-fen_20261120-1742/gguf
ORIG=outputs/gemma4-e2b-fen_20261120-1447/gguf
OLD_MMPROJ=$SMOL/mmproj-smolvlm-fen-q8_0.gguf
NEW_MMPROJ=$SMOL/mmproj-smolvlm-fen-q8_0-1024.gguf
export PYTHONPATH="$PWD/src"
failed=()
problems=0

problem() { echo "PROBLEM: $*" >&2; problems=$((problems + 1)); }

run() {  # print a command, and run it unless --dry-run
  printf '+'; printf ' %q' "$@"; echo
  [ "$DRY_RUN" = 1 ] || "$@"
}

step() {  # step <name> <command...>: keep going after a failure, but remember it
  local name=$1; shift
  echo "== $name ($(date -u +%H:%M:%S) UTC)"
  if ! "$@"; then echo "FAILED: $name" >&2; failed+=("$name"); return 1; fi
}

gpu_is_free() {
  local apps
  # A failing nvidia-smi must not look like a free GPU.
  apps=$(timeout 30 nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader) \
    || { echo "nvidia-smi failed" >&2; return 1; }
  [ -z "$apps" ] || { echo "GPU in use: $apps" >&2; return 1; }
}

checks() {
  echo "== checks"
  timeout 30 nvidia-smi --query-gpu=name,memory.used,memory.total,utilization.gpu --format=csv \
    || problem "nvidia-smi does not answer"
  df -h .
  gpu_is_free || problem "wait for the other GPU job to finish"

  local free_gb boot not_before f
  free_gb=$(df --output=avail -B1G . | tail -1 | tr -d ' ')
  [ "${free_gb:-0}" -ge "$MIN_FREE_GB" ] || problem "only ${free_gb:-?} GB free, $MIN_FREE_GB needed"
  boot=$(awk '$1 == "btime" {print $2}' /proc/stat)
  not_before=$(date -u -d "$NOT_BEFORE" +%s) || not_before=""
  if [ -z "$boot" ] || [ -z "$not_before" ]; then
    problem "cannot compare the boot time with NOT_BEFORE"
  elif [ "$boot" -le "$not_before" ]; then
    problem "the VM has not rebooted since $NOT_BEFORE (last boot: $(date -u -d "@$boot" '+%F %T') UTC)"
  fi

  for f in "$PY" "$LLAMA/build/bin/llama-mtmd-cli"; do
    [ -x "$f" ] || problem "not found or not executable: $f"
  done
  for f in "$LLAMA/gguf-py/gguf/scripts/gguf_set_metadata.py" "$OLD_MMPROJ" "$SMOL/smolvlm-fen-q8_0.gguf" \
           "$QAT/gemma4-e2b-qat-fen-q4_0.gguf" "$QAT/mmproj-gemma4-e2b-qat-fen-q8_0.gguf" \
           "$ORIG/gemma4-e2b-fen-q4_0.gguf" "$ORIG/mmproj-gemma4-e2b-fen-q8_0.gguf" \
           "$HOME/data/image2fen/train.jsonl" "$HOME/data/image2fen/val.jsonl" \
           "$HOME/data/image2fen/test.jsonl" "$HOME/data/paulprt/test.jsonl"; do
    [ -f "$f" ] || problem "missing: $f"
  done
}

image_size_of() {  # image size stored in an mmproj (only reads the file header)
  PYTHONPATH="$LLAMA/gguf-py" "$PY" - "$1" <<'PY'
import sys
from gguf import GGUFReader
print(int(GGUFReader(sys.argv[1]).fields["clip.vision.preproc_image_size"].contents()))
PY
}

make_mmproj() {
  if [ -e "$NEW_MMPROJ" ]; then
    echo "$NEW_MMPROJ already exists: not overwritten"
  else
    local tmp=$NEW_MMPROJ.tmp.$$  # renamed only once it is correct
    run cp --no-clobber "$OLD_MMPROJ" "$tmp" &&
      run env PYTHONPATH="$LLAMA/gguf-py" "$PY" -m gguf.scripts.gguf_set_metadata --force \
        "$tmp" clip.vision.preproc_image_size 1024 &&
      { [ "$DRY_RUN" = 1 ] || [ "$(image_size_of "$tmp")" = 1024 ]; } &&
      run mv --no-clobber "$tmp" "$NEW_MMPROJ" ||
      { [ "$DRY_RUN" = 1 ] || rm -f -- "$tmp"; return 1; }
  fi
  [ "$DRY_RUN" = 1 ] && return 0
  [ "$(image_size_of "$NEW_MMPROJ")" = 1024 ] || { echo "$NEW_MMPROJ is not set to 1024" >&2; return 1; }
  # The original must still match its published checksum.
  grep -F "  $OLD_MMPROJ" results/checksums.sha256 | sha256sum -c -
}

gguf_eval() {  # gguf_eval <name> <model> <mmproj> <config> <template> [extra llama-mtmd-cli arguments]
  local name=$1 model=$2 mmproj=$3 config=$4 template=$5 extra=${6:-}
  if [ -f "$EVAL/$name/report.json" ]; then echo "already done: $EVAL/$name"; return 0; fi
  # "--extra=..." because the value starts with a dash. No GPU for llama.cpp, as in the old runs.
  run env CUDA_VISIBLE_DEVICES= nice "$PY" -m image2fen.eval --backend gguf \
    --dataset configs/datasets/kaggle_val.yaml --n 50 --model "$model" --mmproj "$mmproj" \
    --config "$config" --template "$template" --extra="$extra" --threads 2 \
    --cli "$LLAMA/build/bin/llama-mtmd-cli" --out-dir "$EVAL/$name"
}

train_cnn() {
  if [ -f "$EVAL/cnn_metrics.json" ]; then echo "already done: $EVAL/cnn_metrics.json"; return 0; fi
  [ "$DRY_RUN" = 1 ] || gpu_is_free || return 1  # checked again: step 2 takes a long time
  # A new folder each time: an interrupted run is kept and does not block the next one.
  run "$PY" scripts/train_cnn_baseline.py --device cuda \
    --out-dir "outputs/cnn_baseline_$(date -u +%Y%m%d-%H%M%S)" --report-dir "$EVAL"
}

if [ "$DRY_RUN" = 0 ]; then
  exec 9< "$0"  # lock on the script itself: no lock file to clean up
  flock -n 9 || { echo "already running" >&2; exit 1; }
fi
checks
if [ "$problems" -gt 0 ]; then
  echo "$problems problem(s) found." >&2
  [ "$DRY_RUN" = 1 ] || exit 1
  echo "(dry run: the commands are shown anyway)"
fi

GEMMA_ARGS="--image-min-tokens 256 --image-max-tokens 256"
mmproj_ok=1
step "1. SmolVLM mmproj at 1024 px" make_mmproj || mmproj_ok=0
step "2a. SmolVLM Q8_0, old mmproj (2048 px)" gguf_eval smolvlm_q8_0_mmproj2048 \
  "$SMOL/smolvlm-fen-q8_0.gguf" "$OLD_MMPROJ" configs/smolvlm_256m.yaml configs/smolvlm.jinja
if [ "$mmproj_ok" = 1 ]; then
  step "2b. SmolVLM Q8_0, new mmproj (1024 px)" gguf_eval smolvlm_q8_0_mmproj1024 \
    "$SMOL/smolvlm-fen-q8_0.gguf" "$NEW_MMPROJ" configs/smolvlm_256m.yaml configs/smolvlm.jinja
else
  echo "SKIPPED: 2b (it needs step 1)" >&2
  failed+=("2b (skipped)")
fi
step "2c. Gemma QAT Q4_0" gguf_eval gemma_qat_q4_0 \
  "$QAT/gemma4-e2b-qat-fen-q4_0.gguf" "$QAT/mmproj-gemma4-e2b-qat-fen-q8_0.gguf" \
  configs/gemma4_e2b_qat.yaml configs/gemma4_nothink.jinja "$GEMMA_ARGS"
step "2d. Original Gemma Q4_0" gguf_eval gemma_orig_q4_0 \
  "$ORIG/gemma4-e2b-fen-q4_0.gguf" "$ORIG/mmproj-gemma4-e2b-fen-q8_0.gguf" \
  configs/gemma4_e2b.yaml configs/gemma4_nothink.jinja "$GEMMA_ARGS"
step "3. 64-square CNN" train_cnn

df -h .
if [ "${#failed[@]}" -gt 0 ]; then
  printf 'FAILED: %s\n' "${failed[@]}" >&2
  exit 1
fi
[ "$DRY_RUN" = 1 ] && echo "dry run finished, nothing was run" || echo "all steps finished, reports in $EVAL/"
