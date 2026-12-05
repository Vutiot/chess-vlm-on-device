# Résultats Image2FEN : index

Le détail des résultats est dans `docs/`, par thème. Les sections gardent leur numéro : les renvois
« section N de `results/README.md` » (scripts, configs, docs) se retrouvent avec ce tableau.

| Section | Contenu | Fichier |
|---|---|---|
| 1 | Entraînement et test sur Kaggle | [docs/evaluation.md](../docs/evaluation.md#1-entraînement-et-test-sur-kaggle) |
| 2 | Unsloth contre Hugging Face | [docs/evaluation.md](../docs/evaluation.md#2-unsloth-contre-hugging-face) |
| 3 | GGUF avec llama.cpp | [docs/quantization.md](../docs/quantization.md#3-gguf-avec-llamacpp) |
| 4 | Quantisation simulée (sans llama.cpp) | [docs/quantization.md](../docs/quantization.md#4-quantisation-simulée-sans-llamacpp) |
| 5 | Hors distribution | [docs/evaluation.md](../docs/evaluation.md#5-hors-distribution) |
| 6 | Reproductibilité | [docs/reproducibility.md](../docs/reproducibility.md#6-reproductibilité) |
| 7 | Validateur de FEN et abstention | [docs/evaluation.md](../docs/evaluation.md#7-validateur-de-fen-et-abstention) |
| 8 | Recalcul des scores publiés | [docs/evaluation.md](../docs/evaluation.md#8-recalcul-des-scores-publiés) |
| 9 | Combien d'images pour distinguer 90 % de 95 % ? | [docs/evaluation.md](../docs/evaluation.md#9-combien-dimages-pour-distinguer-90--de-95--) |
| 10 | Réévaluation GGUF avec le prétraitement aligné (02/12/2026) | [docs/quantization.md](../docs/quantization.md#10-réévaluation-gguf-avec-le-prétraitement-aligné-02122026) |
| 11 | Baseline : CNN sur les 64 cases (02/12/2026) | [docs/evaluation.md](../docs/evaluation.md#11-baseline--cnn-sur-les-64-cases-02122026) |
| 12 | Pixel 8 Pro : SmolVLM 1024 px sur le CPU du téléphone (03/12/2026) | [docs/pixel_results.md](../docs/pixel_results.md#12-pixel-8-pro--smolvlm-1024-px-sur-le-cpu-du-téléphone-03122026) |
| 13 | SmolVLM à 512 px sans découpage (03/12/2026) | [docs/quantization.md](../docs/quantization.md#13-smolvlm-à-512-px-sans-découpage-03122026) |
| 14 | Gemma 4 E2B en GGUF K-quant avec imatrix (03/12/2026) | [docs/quantization.md](../docs/quantization.md#14-gemma-4-e2b-en-gguf-k-quant-avec-imatrix-03122026) |
| 15 | Pixel 8 Pro : SmolVLM 512 px avec le patch 1 passe, CPU et GPU Vulkan (03/12/2026) | [docs/pixel_results.md](../docs/pixel_results.md#15-pixel-8-pro--smolvlm-512-px-avec-le-patch-1-passe-cpu-et-gpu-vulkan-03122026) |
| 16 | Graphes : apprentissage, checkpoints, quantification, erreurs (03/12/2026) | [docs/graphs.md](../docs/graphs.md#16-graphes--apprentissage-checkpoints-quantification-erreurs-03122026) |
| 17 | Constats | [docs/graphs.md](../docs/graphs.md#17-constats) |
| 18 | Pixel 8 Pro : Gemma 4 E2B Q4_K_M imatrix ple4, CPU et GPU Vulkan (05/12/2026) | [docs/pixel_results.md](../docs/pixel_results.md#18-pixel-8-pro--gemma-4-e2b-q4_k_m-imatrix-ple4-cpu-et-gpu-vulkan-05122026) |
| 19 | Pixel 8 Pro : noyaux Vulkan pour le Mali, SmolVLM 2,29 s, Gemma img70 4,9 s, `tokembd` écarté, incident OOM (05/12/2026) | [docs/pixel_kernels.md](../docs/pixel_kernels.md#19-résultats-sur-le-pixel-8-pro-05122026) |

Autres docs : [phase 0 de la piste noyau](../docs/pixel_phase0.md) (A/B des options existantes, profilage du
Mali), [protocole Pixel](../docs/pixel_benchmark.md), [projet et installation](../docs/project.md).

Fichiers de ce dossier : `run_metrics.json`, `gguf_val50.json`, `published_ci.json`, `validator.json`,
`training_times.json`, `checksums.sha256`, `runs/`, `eval/`, `plots/` (graphes). `archive/` reste en local,
hors git (petits fichiers des runs lus par `scripts/plot_intermediate.py`).
