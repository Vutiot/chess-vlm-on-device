# Résultats Image2FEN (dataset Kaggle, 10 000 images d'entraînement)

Quadro RTX 5000. Val : 500 images. Loss val : 200 images, toutes les 25 steps.

## Unsloth vs Hugging Face

| Modèle | Méthode | Temps (min) | VRAM max (Go) | Loss val | Val exact | Val cases |
|---|---|---|---|---|---|---|
| SmolVLM-256M | Unsloth LoRA 16-bit | 36 | 2.6 | 0.00223 | 99.2 % | 99.79 % |
| SmolVLM-256M | HF LoRA 16-bit | 61 | 4.42 | 0.00232 | 99.2 % | 99.59 % |
| SmolVLM-256M | HF full fine-tune (sans PEFT) | 39 | 6.34 | 0.00084 | 100.0 % | 100.0 % |
| Gemma 4 E2B QAT | Unsloth QLoRA 4-bit | 130 | 8.24 | 0.0015 | 97.6 % | 99.15 % |
| Gemma 4 E2B QAT | HF QLoRA 4-bit | 220 | 13.08 | 0.02682 | 65.2 % | 98.28 % |
| Gemma 4 E2B QAT | HF non quantisé, vision + 6 couches | 320 | 14.71 | 0.00174 | 98.4 % | 99.57 % |

![Unsloth vs HF](plots/unsloth_vs_hf_10k_kaggle.png)

![Loss train/eval](plots/loss_train_eval_10k_kaggle.png)

![Métriques finales](plots/metrics_10k_kaggle.png)

Notes :

- La VRAM des runs Unsloth a été mesurée sur des runs de 30 steps.
- Gemma non quantisé : seules la vision et les 6 dernières couches sont entraînées (le modèle entier ne tient pas sur la carte). Le run a été repris au step 500 après un disque plein ; son temps est celui du premier passage.
- L'axe du temps du graphe Unsloth vs HF est estimé au prorata des steps.

## GGUF llama.cpp (50 images val, CPU)

| Run | Exact | Cases | FEN valides |
|---|---|---|---|
| gemma_orig_q4_0 | 62 % | 82.7 % | 84 % |
| gemma_orig_q8_0 | 98 % | 100.0 % | 100 % |
| gemma_qat_q4_0 | 0 % | 79.2 % | 98 % |
| gemma_qat_q8_0 | 96 % | 98.0 % | 98 % |
| smol_q4_k_m | 98 % | 98.0 % | 98 % |
| smol_q8_0 | 94 % | 94.0 % | 94 % |

Gemma 4 avec llama.cpp : utiliser `--jinja --chat-template "$(cat configs/gemma4_nothink.jinja)" --image-min-tokens 256 --image-max-tokens 256`.

Les poids ne sont pas dans ce dépôt.
