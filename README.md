# Image2FEN

Chess board image → FEN piece placement, with a small VLM fine-tuned (LoRA/QLoRA, Unsloth) then
quantized to run on-device on a Pixel 8 Pro.

Rewrite of the old `qwen_finetuning (4).ipynb` (Qwen2.5-VL-7B, Kaggle `koryakinp/chess-positions`).

## Dataset

[koryakinp/chess-positions](https://www.kaggle.com/datasets/koryakinp/chess-positions): 100k
synthetic 400×400 2D boards (28 board/piece styles), label = file name (piece placement only, `-`
instead of `/`). 80k train / 20k test. We carve 2k of train for validation and keep test untouched.

Limits: only clean digital diagrams, always white at the bottom, 5–15 pieces, no side-to-move /
castling. Real phone use (screenshots from Lichess/Chess.com, books, photos of a real board) will
need extra data, see "Next steps".

## Models

| config | model | why | on-phone size (Q4) |
|---|---|---|---|
| `configs/gemma4_e2b.yaml` | Gemma 4 E2B (Apr 2026) | Google's on-device model, LiteRT-LM / AICore / llama.cpp support, vision built in | ~3 GB |
| `configs/gemma4_e4b.yaml` | Gemma 4 E4B | bigger sibling if E2B plateaus | ~5 GB |
| `configs/qwen35_0p8b.yaml` | Qwen3.5-0.8B | smallest natively multimodal recent model | ~0.6 GB |
| `configs/smolvlm_256m.yaml` | SmolVLM-256M-Instruct | smallest usable VLM (no ~100M VLM exists), llama.cpp support | ~0.2 GB |

## Usage (WSL, RTX 4070 Laptop 8 GB)

```bash
source ~/venvs/image2fen/bin/activate
python scripts/prepare_data.py --data-dir ~/data/image2fen          # download + manifests
python scripts/train.py configs/qwen35_0p8b.yaml --data-dir ~/data/image2fen --baseline-only
python scripts/train.py configs/qwen35_0p8b.yaml --data-dir ~/data/image2fen --limit 200 --max-steps 20   # smoke
python scripts/train.py configs/gemma4_e2b.yaml --data-dir ~/data/image2fen
python scripts/evaluate.py outputs/<run>/lora --split test --data-dir ~/data/image2fen
python scripts/export_gguf.py outputs/<run>/lora
```

Metrics: `exact` (whole board right), `squares` (per-square accuracy over 64), `valid` (parsable FEN).

## Fixes vs. the old notebook

1. **W&B API key hard-coded in the notebook** (and in its outputs): revoke it on wandb.ai. Use `WANDB_API_KEY` env var.
2. Kaggle download to `'~/dataset/'` (literal `~` folder) then unzip from `./dataset/` → never found.
3. `folder_path` pointed to `test/` (20k) — training on the test set (later run used train, but the notebook doesn't).
4. All 80k images opened eagerly with PIL → RAM / open-file-handle blowup. Now lazy.
5. No validation split, no metric. Now exact-match / per-square / validity.
6. Image after text at training, image before text at inference. Now image first everywhere.
7. 50 random instruction phrasings: useless for a single-task model, a fixed prompt is simpler and shorter.
8. Inference with `temperature=1.5, min_p=0.1` → random corruption of the FEN. Now greedy.
9. Inference cell reloaded with `AutoModel`/`AutoTokenizer` (no vision processor, wrong head).
10. `max_steps=8000` × batch 8 = 64k samples, less than one epoch. Now epochs.
11. 7B model: impossible on a phone, and overkill for this task.

## Remarks

- A plain CNN that classifies the 64 squares (≈1 MB, ~99.9 % on this dataset) beats any VLM on
  speed/size for clean diagrams. A VLM makes sense if we want robustness to arbitrary inputs
  (cropped screenshots, photos, books) and a single model, which is the bet here.
- Augmentation keeps the geometry (no flip/rotation: they change the FEN): rescale, borders,
  colour, blur, JPEG.

## On-device (Pixel 8 Pro, Tensor G3, 12 GB RAM)

- Easiest route: merged model → GGUF Q4_K_M + mmproj f16 → llama.cpp (`llama-mtmd-cli` /
  Android app via JNI). Works for both Gemma 4 and Qwen3.5.
- Gemma-native route: LiteRT-LM (`.litertlm`), GPU accelerated, used by Google AI Edge Gallery.
  To check: conversion of a fine-tuned checkpoint.

## Next steps

- Synthetic data generator with python-chess + many Lichess piece sets/boards, flipped boards
  (black at the bottom), arrows/highlights, plus a small set of real screenshots for test.
