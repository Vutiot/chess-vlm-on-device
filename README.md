# Image2FEN

[![CI](../../actions/workflows/ci.yml/badge.svg)](../../actions/workflows/ci.yml)

A 256M-parameter vision-language model reads a chess board image and returns its FEN piece placement,
offline, in 2.65 s on a Pixel 8 Pro CPU.

## Key results

| Model | Size (GGUF, with vision) | Exact | Time per image |
|---|---|---|---|
| Gemma 4 E2B, LoRA, bf16 | 9.83 GB | 100 % | 12.0 s (VM) |
| Gemma 4 E2B, LoRA, Q4_K_M + imatrix | 3.47 GB | 98 % | 10.5 s (VM) · 20.2 s (Pixel GPU) |
| SmolVLM-256M, 512 px + one-pass patch, Q4_K_M | 0.23 GB | 100 % | 1.7 s (VM) · **2.65 s (Pixel CPU)** · 4.4 s (Pixel GPU) |
| Baseline: CNN on the 64 squares | 1.17 MB | 100 % | ~52 ms (VM) |

*Same 50 Kaggle validation boards, exact = all 64 squares right; VM = 4 CPU threads, model reloaded per
image; Pixel = llama.cpp server, 4 threads, Gemma on Vulkan (Mali-G715), SmolVLM best setting all-CPU
(n = 10, phone cooled before each run, same session as the 4.4 s all-Vulkan run; [A/B](docs/pixel_phase0.md#résultats-de-la-phase-0-pixel-8-pro-05122026)); CNN on the Kaggle test set (n = 1,000), 2 threads.
Details: [docs/graphs.md](docs/graphs.md#16-graphes--apprentissage-checkpoints-quantification-erreurs-03122026).*

![Accuracy, size and latency per quantization, VM and Pixel 8 Pro](results/plots/c_quant_tradeoff.png)

## Findings

- **512 px + a 16-line llama.cpp patch (1 encoder pass instead of 2): 35 s → 2.65 s per image on a Pixel 8 Pro
  CPU** (4.4 s on the Mali GPU, whose vision encoder is slower than the CPU's). [Patch](patches/llama.cpp-5f83714-idefics3-onepass.patch) ·
  [phone results](docs/pixel_results.md#15-pixel-8-pro--smolvlm-512-px-avec-le-patch-1-passe-cpu-et-gpu-vulkan-03122026)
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

[Project and install](docs/project.md) · [Evaluation](docs/evaluation.md) · [Quantization](docs/quantization.md) · [Pixel results](docs/pixel_results.md) · [Pixel protocol](docs/pixel_benchmark.md) · [Graphs](docs/graphs.md) · [Reproducibility](docs/reproducibility.md) · [Results index](results/README.md)

Code under the [MIT license](LICENSE); datasets, images and model weights keep their own terms
([docs/project.md](docs/project.md#data-and-licenses)).
