# Image2FEN

[![CI](../../actions/workflows/ci.yml/badge.svg)](../../actions/workflows/ci.yml)

A 256M-parameter vision-language model reads a chess board image and returns its FEN piece placement,
offline, in 2.3 s on a Pixel 8 Pro (vision encoder on the Mali GPU with our Vulkan kernels, language model on the CPU).

## Why this problem

Reading a chess board turns an image into an exact, structured transcription: 64 squares, each written out
in FEN. This kind of task, copying a grid exactly rather than describing a scene, is probably rare in the
data multimodal models are trained on. The base models agree: before fine-tuning, neither SmolVLM-256M nor
Gemma 4 E2B reads a single board right (0/100 validation boards, 95 % interval [0 ; 3.7 %]); SmolVLM never
returns a valid FEN, Gemma does in 19 % of cases. One epoch on 10,000 images brings them to 99.8 % and
97.7 % on the test set ([evaluation, section 1](docs/evaluation.md#1-entraînement-et-test-sur-kaggle)).
The task is easy for a specialized model, since a 1 MB CNN on the 64 squares reaches 100 %, and fails a
general VLM out of the box. The project measures what it takes to close that gap with a small VLM, and to
run it on a phone. The reason for a VLM over the CNN is one model for arbitrary inputs (screenshots,
photos, books), where the CNN needs a straight board that fills the image; that robustness is not shown
yet (see Limits).

## Key results

| Model | Size (GGUF, with vision) | Exact | Time per image |
|---|---|---|---|
| Gemma 4 E2B, LoRA, bf16 | 9.83 GB | 100 % | 12.0 s (VM) |
| Gemma 4 E2B, LoRA, Q4_K_M + imatrix | 3.47 GB | 98 % | 10.5 s (VM) · 20.2 s (Pixel GPU) |
| Gemma 4 E2B, 64 image tokens (img70), Q4_K_M + imatrix | 3.14 GB | 96 % (HF test: 97.7 %) | 6.0 s (VM) · **4.9 s (Pixel)** |
| SmolVLM-256M, 512 px + one-pass patch, Q4_K_M | 0.23 GB | 100 % | 1.7 s (VM) · **2.29 s (Pixel)** · 2.62 s (Pixel CPU) |
| Baseline: CNN on the 64 squares | 1.17 MB | 100 % | ~52 ms (VM) |

*Same 50 Kaggle validation boards, exact = all 64 squares right; VM = 4 CPU threads, model reloaded per
image; Pixel = llama.cpp server, 4 threads, phone cooled before each run; **bold** = vision encoder on the
Mali-G715 with our kernels, LLM on the CPU, median of 10 images (SmolVLM: 50/50 and 2.33 s over the 50
images; Gemma img70: 10/10), Gemma 256 tokens all on Vulkan ([kernels](docs/pixel_kernels.md#19-résultats-sur-le-pixel-8-pro-05122026)); HF test = Kaggle test, n = 1,000; CNN on the Kaggle test set (n = 1,000), 2 threads.
Details: [docs/graphs.md](docs/graphs.md#16-graphes--apprentissage-checkpoints-quantification-erreurs-03122026).*

![Accuracy, size and latency per quantization, VM and Pixel 8 Pro](results/plots/c_quant_tradeoff.png)

## Findings

- **512 px + a 16-line llama.cpp patch (1 encoder pass instead of 2): 35 s → 2.65 s per image on a Pixel 8 Pro
  CPU.** [Patch](patches/llama.cpp-5f83714-idefics3-onepass.patch) ·
  [phone results](docs/pixel_results.md#15-pixel-8-pro--smolvlm-512-px-avec-le-patch-1-passe-cpu-et-gpu-vulkan-03122026)
- **Vulkan kernels written for the Mali-G715 (no matrix cores, warp 16): flash attention ×2.7, matmul ×2.1,
  SmolVLM vision encoder −47 % (2.49 → 1.32 s).** Encoder on the GPU + LLM on the CPU: 2.29 s per image, faster
  than all-CPU (2.62 s). [Kernels and results](docs/pixel_kernels.md) · [patches](patches/)
- **Gemma 4 retrained with 64 image tokens instead of 256 keeps its test accuracy (97.7 %) and runs in 4.9 s
  on the Pixel instead of 20.2 s.** [Details](docs/pixel_kernels.md#gemma-4-e2b-img70-20261205-104016-q4_k_m-imatrix-ple4)
- **Matching the input resolution to the data (400×400 boards) trains SmolVLM 3.5× faster at equal
  accuracy:** 11 min instead of 36–40 min, 99.4 % in both cases. [Details](docs/quantization.md#13-smolvlm-à-512-px-sans-découpage-03122026)
- **Gemma 4 in 4 bits needs an importance matrix:** Q4_K_M + imatrix 98 % (run 0759), against 62 % for
  Q4_0 without imatrix (run 1447) and 0 % from the QAT fine-tune (run 1742). [Details](docs/quantization.md#14-gemma-4-e2b-en-gguf-k-quant-avec-imatrix-03122026)
- **Every score has its 95 % Wilson interval, and a 1 MB CNN is the baseline.**
  [Intervals](docs/evaluation.md#8-recalcul-des-scores-publiés) · [CNN](docs/evaluation.md#11-baseline--cnn-sur-les-64-cases-02122026)

**Limits:** rendered boards only, no real photo tested yet ([docs/project.md](docs/project.md#limits)).

## Quick start

```bash
pip install ".[demo,dev]"
pytest -q                                   # no GPU, model or dataset needed
python -m image2fen.serve --backend fake    # demo page with a fixed answer: http://127.0.0.1:8000
```

## Documentation

[Project and install](docs/project.md) · [Evaluation](docs/evaluation.md) · [Quantization](docs/quantization.md) · [Pixel results](docs/pixel_results.md) · [Mali kernels](docs/pixel_kernels.md) · [Pixel protocol](docs/pixel_benchmark.md) · [Graphs](docs/graphs.md) · [Reproducibility](docs/reproducibility.md) · [Results index](results/README.md)

Code under the [MIT license](LICENSE); datasets, images and model weights keep their own terms
([docs/project.md](docs/project.md#data-and-licenses)).
