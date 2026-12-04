# Reproductibilité

Métriques (exact, cases, FEN valides), intervalles de confiance et précautions de lecture : en tête de [evaluation.md](evaluation.md). Les sections gardent leur numéro d'origine ; l'index est dans [results/README.md](../results/README.md). **Chaque section utilise ses propres runs. Ne pas combiner les chiffres de sections différentes.**

## 6. Reproductibilité

- **Dépendances :** `requirements-lock.txt` et `pyproject.toml` donnent les versions installées sur la
  VM le 01/12/2026. Le venv n'a pas été figé au moment des runs de novembre : rien ne prouve qu'il
  était identique à cette date.
- **Modèles de base :** les révisions sont épinglées dans `src/image2fen/revisions.py`, à partir du
  cache Hugging Face de la VM.
  - SmolVLM : le cache contient deux révisions. Les dates des snapshots et le template enregistré avec
    les adapters indiquent que les runs du 09/11 (test, paulprt, GGUF) ont utilisé `7e3e67ed`, la
    version épinglée, et ceux du 20/11 `d039ab0d`. Les poids et les réglages d'image sont les mêmes ;
    le template ne change que pour des contenus en texte brut, que ce projet n'utilise pas. Les
    prompts sont donc identiques.
  - Gemma d'origine en QLoRA : en 4-bit, Unsloth remplace `unsloth/gemma-4-E2B-it` par
    `unsloth/gemma-4-E2B-it-unsloth-bnb-4bit` et ignore la révision demandée. Le code demande donc
    directement ce second dépôt, celui que citent les adapters.
  - Gemma 4 E4B n'est pas dans le cache : aucune révision n'est épinglée (avertissement au chargement).
  - **Limite :** quand Unsloth charge un dossier LoRA (`evaluate.py`, `export_gguf.py`, `eval_loss.py`,
    `sim_quant.py`), il prend le modèle de base **sans révision**. `merge_lora.py` et
    `merge_lora_manual.py` utilisent bien la révision épinglée.
- **llama.cpp :** commit `5f837145d86ecc62333f3b83835c64275fdaa90e`, cloné sur la VM le 20/11/2026 et
  inchangé depuis.
- **paulprt :** le code de préparation d'origine n'a pas été retrouvé. `scripts/prepare_paulprt.py` a
  été reconstitué à partir des fichiers parquet et des manifestes utilisés. Il redonne exactement val
  et test. Pour train, il redonne les mêmes 56 144 lignes **dans un autre ordre**, car le mélange
  d'origine reste inconnu. Les images sont les octets des parquets (600 images comparées, identiques).
- **15 plateaux Lichess/Chess.com :** `data/ood15.csv` donne pour chacun le nom, la source, le thème, le
  FEN et le SHA-256 de l'image. Ni les images ni les URL d'origine ne sont dans le dépôt : le code et
  les URL qui les ont générées n'ont pas été retrouvés.
- **Graphes :** `scripts/plot_10k_kaggle.py` et `scripts/plot_unsloth_vs_hf.py` ne lisent que
  `results/` et écrivent dans `results/plots/`. `scripts/extract_run_metrics.py` recrée
  `results/run_metrics.json` à partir des logs (hors git). `loss_10k_kaggle.png` n'a pas de script dans
  le dépôt.
- **GGUF :** `results/checksums.sha256` donne le SHA-256 des 9 fichiers évalués en [section 3](quantization.md#3-gguf-avec-llamacpp) (6 modèles
  de texte et 3 mmproj Q8_0). Depuis la racine du dépôt, avec les fichiers dans `outputs/` :
  `sha256sum -c results/checksums.sha256`.
