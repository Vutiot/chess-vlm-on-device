# Prétraitement : évaluation HF contre GGUF (llama.cpp)

Comparaison faite **en lisant le code et les métadonnées des fichiers GGUF**, sans lancer de modèle.
Versions : llama.cpp `5f83714` (celle des GGUF), transformers 5.17.0. Les scores GGUF de
`results/README.md` viennent de **l'ancien** `eval_gguf.py` et **n'ont pas été recalculés**.

## Conclusion après réévaluation (02/12/2026)

Les 4 réévaluations de `scripts/run_after_reboot.sh` ont tourné le 02/12 avec le script corrigé, sur les
50 mêmes images de val. Voir la section 10 de `results/README.md`.

- **SmolVLM : le mmproj réglé à 2048 px explique très probablement les FEN tronqués et la lenteur.** Avec
  l'ancien mmproj, le nouveau script redonne exactement le score publié (94 %, mêmes 3 erreurs, dont les
  2 FEN tronqués). Le template, le redimensionnement et la limite de tokens ne changeaient donc rien.
  Seul le mmproj réglé à 1024 px change le résultat : 98 %, **aucun FEN tronqué**, environ 10 s par image
  au lieu de 33 s. Avec seulement 2 sorties tronquées et n = 50, ce n'est pas une preuve, mais c'est la
  seule différence entre les deux runs.
- **Gemma QAT Q4_0 : toujours 0 %** avec un prétraitement identique à HF. **Le prétraitement n'est pas en
  cause** : il reste la quantisation Q4_0 du texte, ou son exécution dans llama.cpp. Rien ici ne permet de
  trancher entre les deux. Gemma d'origine en Q4_0 reste à 62 %.

## Résumé de l'analyse (01/12/2026, avant réévaluation)

1. **SmolVLM : le mmproj évalué n'utilise pas la bonne taille d'image.** Le modèle a été entraîné et
   évalué sous HF avec `longest_edge: 1024`, soit 2×2 tuiles + 1 vue globale = 5 images (320 tokens
   d'image). Le mmproj GGUF contient `clip.vision.preproc_image_size = 2048`, soit 4×4 + 1 = 17 images
   (1 088 tokens). Cause : `merge_lora.py` enregistrait le processeur **d'origine** (2048) dans
   `merged_f16/`, et `convert_hf_to_gguf.py` recopie cette valeur. Cela explique sans doute une partie
   du temps par image des GGUF SmolVLM (36 à 39 s).
2. **Les FEN tronqués ne viennent ni de `-n`, ni de la lecture de la dernière ligne.** Deux sorties sur
   50 sont tronquées, uniquement avec SmolVLM Q8_0, et il leur manque seulement le dernier caractère
   (`1`). Elles sont très loin de la limite de 100 tokens, et aucune réponse HF enregistrée dans les
   fichiers relus ne tient sur plusieurs lignes. Le modèle s'est probablement arrêté un token trop tôt.
   Les écarts 1 à 3 du tableau sont des causes **possibles**, mais Q4_K_M, évalué avec le même mmproj et
   l'ancien script, n'a pas tronqué ces images : rien n'est prouvé.
3. **Le 0 % de Gemma QAT en Q4_0 ne s'explique pas par ces écarts.** Q8_0 et Q4_0 utilisent le même
   mmproj, les mêmes images et le même template ; seuls les poids du texte changent. Q8_0 obtient
   96 % et Q4_0 0 %. Les écarts communs ne peuvent donc pas expliquer la chute à eux seuls, même si les
   deux versions peuvent y réagir différemment. Il faut d'abord regarder la quantisation Q4_0 du texte
   (ou son exécution dans llama.cpp). Même raisonnement pour Gemma d'origine (98 % contre 62 %).

## Écarts

| # | Étape | HF (`infer.py`, `data.py`) | Ancien chemin GGUF | Correction |
|---|---|---|---|---|
| 1 | **Tuiles SmolVLM** | 1024 px : 4 tuiles + 1 vue globale | 2048 px (métadonnée du mmproj) : 16 + 1 | `merge_lora*.py` garde le processeur de l'adapter. **Les mmproj existants restent faux** : corriger une copie (voir plus bas). |
| 2 | **Première taille** | redimensionnement bicubique (PIL) vers 512 (SmolVLM) ou 448 (Gemma) | image d'origine (400 px), sans cette étape | même `FenSFTDataset.load_image`, puis PNG sans perte |
| 3 | **Template SmolVLM** | `<\|im_start\|>User:<image>…` | template natif (jinja désactivé par défaut) : `User: <image>…`, avec une **espace en trop** | `configs/smolvlm.jinja` avec `--template`, identique au prompt HF (testé) |
| 4 | **Limite de tokens** | 96 | 100 | `MAX_NEW_TOKENS = 96` dans `data.py`, pour les deux chemins. La plus longue réponse enregistrée dans les fichiers relus fait 64 caractères : augmenter la limite ne changerait rien. |
| 5 | **Lecture de la sortie** | texte généré, puis première suite de 8 rangées | dernière ligne de stdout (où llama.cpp peut aussi écrire ses messages INFO) | recherche par regex dans toute la sortie. FEN jamais réparé, stdout complet enregistré, sorties tronquées signalées, échec si la commande échoue. |

Détails vérifiés, sans écart trouvé :

- **Ordre et prompt :** image avant le texte dans les deux cas. Le texte était identique ; il vient
  désormais de `data.PROMPT` des deux côtés.
- **Décodage :** greedy (`do_sample=False` et `--temp 0`).
- **Séparateurs de tuiles Idefics3 :** même structure dans les deux codes pour une grille donnée
  (`<fake_token_around_image><row_r_col_c>`, retour à la ligne entre rangées, double retour à la ligne
  avant `<global-img>`). Les tokens réellement produits n'ont pas été comparés.
- **Taille Gemma :** les deux arrivent à 768×768, donc 256 tokens. HF part d'un budget de 280 et
  arrondit au multiple de 48 px inférieur. llama.cpp arrive au même résultat avec
  `--image-min-tokens 256 --image-max-tokens 256` (calcul refait pour des entrées de 400, 440, 448 et
  512 px). **Sans ces options, llama.cpp choisirait 432 px.**
- **Template Gemma :** `configs/gemma4_nothink.jinja` était déjà utilisé. Le BOS du template est retiré
  par `common/chat.cpp` quand le tokenizer ajoute le sien. Les tokens n'ont pas été comparés.

Différences qui restent :

- **Interpolation :** HF utilise PIL puis torchvision (avec antialiasing pour Gemma), llama.cpp son
  propre code. C'est Lanczos pour les tuiles SmolVLM et bicubique pour Gemma des deux côtés, mais
  l'implémentation peut différer : les pixels peuvent légèrement varier.
- **Fin de génération :** `eos_token_id` vaut 1 dans le GGUF Gemma QAT et 106 dans celui de Gemma
  d'origine. L'effet sur l'arrêt n'a pas été testé ; QAT Q8_0, qui obtient 96 %, utilise le même
  tokenizer QAT.
- **mmproj en Q8_0 :** la vision est quantisée, contrairement à l'évaluation HF.
- **Gemma, poids fusionnés :** `merge_lora_manual.py` n'a pas été vérifié ici. Q8_0 à 96-98 % suggère
  que la fusion est correcte.
- **`is_truncated` est une heuristique :** une rangée manquante (erreur de lecture) ne se distingue pas
  d'une sortie coupée.

## Corriger le mmproj SmolVLM sans reconvertir

Ne pas modifier l'original : ses SHA-256 sont dans `results/checksums.sha256`. Travailler sur une copie
(104 Mo) :

```bash
cd ~/Projects/Image2FEN; P=~/venvs/image2fen/bin/python
G=outputs/smolvlm-256m-fen_20261109-0943/gguf
cp $G/mmproj-smolvlm-fen-q8_0.gguf $G/mmproj-smolvlm-fen-q8_0-1024.gguf
PYTHONPATH=~/llama.cpp/gguf-py $P -m gguf.scripts.gguf_set_metadata --force \
  $G/mmproj-smolvlm-fen-q8_0-1024.gguf clip.vision.preproc_image_size 1024
PYTHONPATH=~/llama.cpp/gguf-py $P -m gguf.scripts.gguf_dump --no-tensors \
  $G/mmproj-smolvlm-fen-q8_0-1024.gguf | grep preproc_image_size   # doit afficher 1024
```

`--image-max-tokens 256` donnerait aussi une grille 2×2, mais par un autre chemin de redimensionnement
(bicubique, vue globale tirée directement de l'image de départ). Il vaut mieux corriger la métadonnée.

## Réévaluer (fait le 02/12/2026, voir la conclusion plus haut)

`scripts/run_after_reboot.sh` enchaîne tout ceci : la copie corrigée du mmproj, les réévaluations (SmolVLM
Q8_0 avec les deux mmproj, Gemma QAT et d'origine en Q4_0) et la baseline CNN. Il refuse de démarrer si la
VM n'a pas redémarré, si le GPU est occupé ou s'il reste moins de 5 Go. Voir d'abord les commandes avec
`scripts/run_after_reboot.sh --dry-run`. Les commandes ci-dessous permettent de lancer une réévaluation à
la main.

À lancer après le redémarrage de la VM, sur CPU, quand plus rien d'autre ne tourne. Ce sont les 50 mêmes
images de val. Utiliser de nouveaux noms de fichiers pour garder les anciens logs.

```bash
cd ~/Projects/Image2FEN; P=~/venvs/image2fen/bin/python
# SmolVLM Q8_0, avec le mmproj corrigé ci-dessus
G=outputs/smolvlm-256m-fen_20261109-0943/gguf
nice $P scripts/eval_gguf.py $G/smolvlm-fen-q8_0.gguf $G/mmproj-smolvlm-fen-q8_0-1024.gguf \
  --config configs/smolvlm_256m.yaml --template configs/smolvlm.jinja --n 50 \
  --out logs/gguf_smol_q8_0_val50_aligned.jsonl > logs/gguf_smol_q8_0_val50_aligned.log 2>&1

# Gemma 4 E2B QAT Q4_0
G=outputs/gemma4-e2b-qat-fen_20261120-1742/gguf
nice $P scripts/eval_gguf.py $G/gemma4-e2b-qat-fen-q4_0.gguf $G/mmproj-gemma4-e2b-qat-fen-q8_0.gguf \
  --config configs/gemma4_e2b_qat.yaml --template configs/gemma4_nothink.jinja \
  --extra "--image-min-tokens 256 --image-max-tokens 256" --n 50 \
  --out logs/gguf_gemma_qat_q4_0_val50_aligned.jsonl > logs/gguf_gemma_qat_q4_0_val50_aligned.log 2>&1
```

Pour savoir quel écart compte sur SmolVLM, relancer aussi avec le mmproj **d'origine** : seul l'écart 1
change alors. Pour Gemma d'origine en Q4_0, utiliser `outputs/gemma4-e2b-fen_20261120-1447/gguf/` et
`configs/gemma4_e2b.yaml`. À n = 50, une image vaut 2 points : pour conclure, augmenter `--n`.
