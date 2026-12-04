# Project details: data, models, install, usage

Rewrite of the old `qwen_finetuning (4).ipynb` (Qwen2.5-VL-7B, Kaggle `koryakinp/chess-positions`).
Results, with the run, split and sample size behind each number: [results/README.md](../results/README.md)
(index of the detailed result files in `docs/`).

## Dataset

[koryakinp/chess-positions](https://www.kaggle.com/datasets/koryakinp/chess-positions): 100k
synthetic 400×400 2D boards (28 board/piece styles), label = file name (piece placement only, `-`
instead of `/`). 80k train / 20k test. We carve 2k of train for validation and keep test untouched.

Limits: only clean digital diagrams, always white at the bottom, 5–15 pieces, no side-to-move /
castling. Real use (screenshots from Lichess/Chess.com, books, photos of a real board) will
need extra data, see "Next steps".

## Models

| config | model | why | Q4 size, text + vision |
|---|---|---|---|
| `configs/gemma4_e2b.yaml` | Gemma 4 E2B (Apr 2026) | Google's on-device model, LiteRT-LM / AICore / llama.cpp support, vision built in | 3.5–4.6 GB (GGUF files with the Q8_0 mmproj, depending on the Q4 type, see [quantization.md](quantization.md)) |
| `configs/gemma4_e4b.yaml` | Gemma 4 E4B | bigger sibling if E2B plateaus | ~5 GB (estimate, not exported) |
| `configs/qwen35_0p8b.yaml` | Qwen3.5-0.8B | smallest natively multimodal recent model | ~0.6 GB (estimate, not exported) |
| `configs/smolvlm_256m.yaml` | SmolVLM-256M-Instruct | smallest usable VLM (no ~100M VLM exists), llama.cpp support | 0.23 GB (GGUF files: Q4_K_M + Q8_0 mmproj) |
| `configs/smolvlm_256m_512.yaml` | SmolVLM-256M-Instruct, 512 px, no tiling | same training, input size matched to the 400×400 boards | 0.23 GB (same files) |

## Install

```bash
uv venv -p 3.12 ~/venvs/image2fen && source ~/venvs/image2fen/bin/activate
uv pip install -r requirements-lock.txt && uv pip install --no-deps -e .
```

`pyproject.toml` pins the direct dependencies (extras `data`, `train`, `plot`, `demo`, `dev`),
`requirements-lock.txt` the whole environment (Linux x86_64, CUDA). Base models are loaded at the
Hub revisions listed in `src/image2fen/revisions.py`.

## Usage (WSL, RTX 4070 Laptop 8 GB)

```bash
source ~/venvs/image2fen/bin/activate
python scripts/prepare_data.py --data-dir ~/data/image2fen          # download + manifests
python scripts/prepare_paulprt.py --data-dir ~/data/paulprt         # optional, from downloaded parquet files
python scripts/train.py configs/qwen35_0p8b.yaml --data-dir ~/data/image2fen --baseline-only
python scripts/train.py configs/qwen35_0p8b.yaml --data-dir ~/data/image2fen --limit 200 --max-steps 20   # smoke
python scripts/train.py configs/gemma4_e2b.yaml --data-dir ~/data/image2fen
python scripts/evaluate.py outputs/<run>/lora --config configs/gemma4_e2b.yaml --split test --data-dir ~/data/image2fen
python scripts/export_gguf.py outputs/<run>/lora
```

Evaluation of any model or saved predictions, with confidence intervals (datasets in `configs/datasets/`):

```bash
python -m image2fen.eval --backend predictions --dataset configs/datasets/kaggle_test.yaml \
    --predictions outputs/<run>/lora/test_preds.jsonl --out-dir outputs/eval/<name>
```

The `gguf` backend has run on real models (re-evaluation of 02/12/2026,
[quantization.md](quantization.md#10-réévaluation-gguf-avec-le-prétraitement-aligné-02122026)); the `hf`
backend has not been run with a real model yet.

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
11. 7B model: too large for the smartphone target, and overkill for this task.

## Remarks

- For clean diagrams, a small CNN that classifies each of the 64 squares is the obvious lighter
  alternative. It was measured (`scripts/train_cnn_baseline.py`, 1.17 MB, about 52 ms per image on 2 CPU
  threads, one run): 100 % exact on the Kaggle test (n = 1,000) and 13/15 on the Lichess/Chess.com
  renders, against 5/15 and 4/15 for the VLMs. These renders are clean and cropped exactly to the
  board, the ideal case for a model that cuts the image into 64 equal squares. It fails on paulprt
  (1.4 %), like the VLMs trained on Kaggle, and was not tested on photos
  ([evaluation.md, section 11](evaluation.md#11-baseline--cnn-sur-les-64-cases-02122026)). It needs a
  straight board that fills the image. The bet on a VLM is robustness to arbitrary inputs (cropped
  screenshots, photos, books) with a single model. The current models do not show that robustness yet,
  see "Limits".
- Augmentation keeps the geometry (no flip/rotation: they change the FEN): rescale, borders,
  colour, blur, JPEG.

## Smartphone target (Pixel 8 Pro, Tensor G3, 12 GB RAM)

Measured on 03/12/2026 for SmolVLM, with llama.cpp driven over `adb` from a Windows PC
([pixel_results.md](pixel_results.md); protocol: [pixel_benchmark.md](pixel_benchmark.md)). Same 50 images
and GGUF files as the VM.

- SmolVLM 1024 px (4 tiles + global view), CPU: 35.0 s per image, 49/50 exact, same outputs as the VM.
- SmolVLM 512 px with the one-pass patch: 6.5 s per image on the CPU and 4.3 s on the GPU (Vulkan,
  Mali-G715), 50/50 exact on both. The hybrid mode (encoder on the GPU, LLM on the CPU) is slower.
- Gemma 4 E2B has not been run on the phone yet. Candidate: Q4_K_M with imatrix and per-layer embeddings
  in Q4_K, 3.47 GB with the mmproj, 98 % on the VM
  ([quantization.md, section 14](quantization.md#14-gemma-4-e2b-en-gguf-k-quant-avec-imatrix-03122026)).
- llama.cpp route: merged model → GGUF + **Q8_0 mmproj**, the only mmproj evaluated. f16 mmproj files
  were exported but not evaluated. SmolVLM Q4_K_M scored 98 % exact. Gemma 4 E2B in plain Q4_0 did not
  hold up: 62 % for the original model, 0 % for QAT; with an importance matrix, Q4_K_M keeps 98 %.
  Qwen3.5-0.8B was not exported.
- The SmolVLM mmproj evaluated at first used 2048 px instead of the 1024 px used in training. With a
  corrected copy, SmolVLM Q8_0 scored 98 % instead of 94 % (n = 50, overlapping intervals), with no
  truncated FEN, at about 10 s per image instead of 33 s. Gemma QAT Q4_0 stays at 0 % with the same
  preprocessing as HF: the Q4_0 quantization is in question, not the preprocessing
  ([quantization.md, section 10](quantization.md#10-réévaluation-gguf-avec-le-prétraitement-aligné-02122026)).
- Gemma-native route, not tried: LiteRT-LM (`.litertlm`), used by Google AI Edge Gallery. To check:
  conversion of a fine-tuned checkpoint (feasibility notes in
  [quantization.md, section 14](quantization.md#litert-lm--faisabilité-sans-installation)).

## Demo

Local web page: upload a board image, get the FEN, the board and a Lichess analysis link, or "Je ne sais
pas" when the answer is truncated or impossible (`validate.py`). A possible board can still be wrong.

```bash
pip install ".[demo]"
python -m image2fen.serve --backend fake     # fixed answer, no model: http://127.0.0.1:8000
G=outputs/smolvlm-256m-fen_20261109-0943/gguf
python -m image2fen.serve --backend gguf --model $G/smolvlm-fen-q4_k_m.gguf \
    --mmproj $G/mmproj-smolvlm-fen-q8_0-1024.gguf \
    --config configs/smolvlm_256m.yaml --template configs/smolvlm.jinja
curl --data-binary @board.png http://127.0.0.1:8000/fen
```

- The **demo's gguf backend has not been run with a real model yet** (the evaluation used the same
  code). The `-1024` mmproj is made by `scripts/run_after_reboot.sh`, see
  [hf_vs_gguf_preprocessing.md](hf_vs_gguf_preprocessing.md). `llama-mtmd-cli` reloads the model
  for each image: about 10 s per image for SmolVLM on the VM's CPU (2 threads).
- The image must be cropped to the board, with white at the bottom: the demo does not detect the board.
  It is resized like in the evaluation (which makes it square).
- The image does not say whose turn it is: the Lichess link assumes white to move, no castling.
- It has no authentication and listens on 127.0.0.1 only. The image stays on this machine; opening the
  Lichess link sends the position to Lichess.

## Limits

- **Out of distribution:** each model works on the board style it was trained on and fails on others.
  Trained on Kaggle, SmolVLM gets 0 % and Gemma 6 % exact on paulprt boards (n = 100). Trained on
  paulprt, both get 0 % on Kaggle (n = 500).
- **No photos:** the only other test is 15 board images rendered by Lichess and Chess.com. They are
  neither photos nor user screenshots. The Kaggle models get 5/15 (SmolVLM) and 4/15 (Gemma) exact,
  the paulprt models 1/15 and 2/15.
- **Small GGUF sample:** n = 50, so one image is worth 2 points. The phone runs were made over USB from a
  PC, with the phone warm and its CPU frequencies capped.
- The 99.8 % is for the model before GGUF conversion, on Kaggle only.

## Data and licenses

This repository does not redistribute any board images from the datasets; the only images it contains
are result plots.

| source | use | license |
|---|---|---|
| `koryakinp/chess-positions` (Kaggle) | training, val, test | to be checked |
| `paulprt/chess-board-to-fen` (Hugging Face) | training, val, test | listed as CC BY-NC, to be confirmed on the dataset page |
| Lichess and Chess.com board renders | 15 test images | to be checked |

Check these licenses before publishing any image or model weights trained on this data.

The [MIT license](../LICENSE) covers **this repository's code only**. It does not cover the datasets, the
board images, or the base models and weights derived from them, which keep their own terms.

## Tests

`pytest -q` (`pip install ".[demo,dev]"` is enough: no GPU, PyTorch or dataset).

## Next steps

- Synthetic data generator with python-chess + many Lichess piece sets/boards, flipped boards
  (black at the bottom), arrows/highlights, plus a small set of real screenshots for test.
- Real photos of boards, annotated with [annotation_guide.md](annotation_guide.md).
- Gemma 4 E2B on the phone (Q4_K_M imatrix, per-layer embeddings in Q4_K), and a smaller image-token
  budget for Gemma (70 or 140 instead of 256).
