# Quantisation GGUF et llama.cpp : résultats détaillés

Métriques (exact, cases, FEN valides), intervalles de confiance et précautions de lecture : en tête de [evaluation.md](evaluation.md). Les sections gardent leur numéro d'origine ; l'index est dans [results/README.md](../results/README.md). **Chaque section utilise ses propres runs. Ne pas combiner les chiffres de sections différentes.**

## 3. GGUF avec llama.cpp

Split : **val Kaggle, n = 50** (les 50 premières images), CPU de la VM, vision (mmproj) en **Q8_0**
pour toutes les lignes. **À n = 50, une image vaut 2 points** : de petits écarts, comme 98 % contre
94 % ou 96 %, ne permettent pas de classer les modèles.

Runs : SmolVLM = `smolvlm-256m-fen_20261109-0943` ([section 1](evaluation.md#1-entraînement-et-test-sur-kaggle)) ; Gemma d'origine =
`gemma4-e2b-fen_20261120-1447` (la relance, **pas** le run testé sur 1 000 images) ; Gemma QAT =
`gemma4-e2b-qat-fen_20261120-1742` (Unsloth QLoRA, [section 2](evaluation.md#2-unsloth-contre-hugging-face)).

| Modèle | Texte | Taille texte | Taille mmproj Q8_0 | Total | Exact | Cases | FEN valides |
|---|---|---|---|---|---|---|---|
| SmolVLM-256M | Q4_K_M | 125 Mo | 104 Mo | 229 Mo | 98 % [89,5 ; 99,6] | 98,0 % [94 ; 100] | 98 % |
| SmolVLM-256M | Q8_0 | 175 Mo | 104 Mo | 279 Mo | 94 % [83,8 ; 97,9] | 94,0 % [86 ; 100] | 94 % |
| Gemma 4 E2B d'origine | Q8_0 | 4,95 Go | 557 Mo | 5,50 Go | 98 % [89,5 ; 99,6] | 99,97 % [99,91 ; 100] | 100 % |
| Gemma 4 E2B d'origine | Q4_0 | 3,35 Go | 557 Mo | 3,91 Go | 62 % [48,2 ; 74,1] | 82,7 % [71,34 ; 92,44] | 84 % |
| Gemma 4 E2B QAT | Q8_0 | 4,95 Go | 557 Mo | 5,50 Go | 96 % [86,5 ; 98,9] | 98,0 % [93,94 ; 100] | 98 % |
| Gemma 4 E2B QAT | Q4_0 | 3,35 Go | 557 Mo | 3,91 Go | **0 %** [0 ; 7,1] | 79,2 % [74,88 ; 82,44] | 98 % |

Tailles en unités décimales (1 Go = 10⁹ octets).

- **mmproj : utiliser Q8_0, le seul évalué.** Les fichiers f16 exportés (190 Mo pour SmolVLM, 986 Mo
  pour Gemma QAT) n'ont pas été évalués.
- **Gemma en Q4 pèse 3,9 à 4,4 Go avec la vision**, pas seulement 3,35 Go : 3,91 Go en Q4_0 + mmproj
  Q8_0, 4,40 Go en Q4_K_M (3,42 Go) + mmproj f16. Cette dernière combinaison n'a pas été évaluée.
- SmolVLM Q8_0 : 3 FEN invalides sur 50. Deux sont tronqués (le dernier caractère manque) et un contient
  un pion en trop, erreur que Q4_K_M fait aussi sur la même image. Cause non cherchée.
- Gemma QAT Q4_0 : 98 % des FEN sont valides mais aucun plateau n'est exact. Les « 79,2 % de cases »
  trompent, car la plupart des cases d'un plateau Kaggle sont vides. Cause non cherchée.

Gemma 4 avec llama.cpp (options utilisées pour l'évaluation) :
`--jinja --chat-template "$(cat configs/gemma4_nothink.jinja)" --image-min-tokens 256 --image-max-tokens 256`.

## 4. Quantisation simulée (sans llama.cpp)

Modèle : SmolVLM **entraîné sur paulprt** (run `smolvlm-256m-fen-paulprt_20261109-1426`,
checkpoint 2700). Split : **test paulprt, n = 200**. Les poids d'une seule partie sont arrondis
(`scripts/sim_quant.py`, proche de Q4_1) ; l'autre reste en 16-bit. Ce ne sont **pas** des fichiers
GGUF : ces chiffres ne se comparent pas à ceux de la [section 3](#3-gguf-avec-llamacpp).

| Partie quantisée | 16-bit (référence) | Q8_0 | Q4 |
|---|---|---|---|
| Texte | 99,5 % [97,2 ; 99,9] | 99,5 % [97,2 ; 99,9] | **96,5 %** (−3 points) [93 ; 98,3] |
| Vision | 99,5 % [97,2 ; 99,9] | 99,5 % [97,2 ; 99,9] | **100 %** (sans perte) [98,1 ; 100] |

Score : exact. À n = 200, une image vaut 0,5 point : l'écart entre 99,5 % et 100 % est d'une seule image.

## 10. Réévaluation GGUF avec le prétraitement aligné (02/12/2026)

`scripts/run_after_reboot.sh` (`scripts/eval_gguf.py` corrigé, `python -m image2fen.eval --backend gguf`) :
**val Kaggle, n = 50** (les 50 mêmes images qu'en [section 3](#3-gguf-avec-llamacpp)), CPU de la VM, 2 threads. Prétraitement aligné
sur HF : même redimensionnement, même prompt, template SmolVLM exact, 96 tokens au maximum. Les rapports
sont dans `results/eval/<nom>/report.json`. Les sorties brutes de llama.cpp (`predictions.jsonl`) restent
hors git. **Les chiffres de la [section 3](#3-gguf-avec-llamacpp) ne changent pas.**

| Modèle | mmproj | Exact [IC 95 %] | Cases [IC 95 %] | FEN valides | FEN tronqués | Temps par image |
|---|---|---|---|---|---|---|
| SmolVLM-256M Q8_0 | Q8_0, 2048 px (celui de la [section 3](#3-gguf-avec-llamacpp)) | 94 % [83,8 ; 97,9] | 94,0 % [86 ; 100] | 94 % | 2 | ~33 s |
| SmolVLM-256M Q8_0 | **Q8_0 corrigé, 1024 px** | **98 % [89,5 ; 99,6]** | 98,0 % [94 ; 100] | 98 % | **0** | **~10 s** |
| Gemma 4 E2B QAT Q4_0 | Q8_0 | 0 % [0 ; 7,1] | 79,1 % [74,84 ; 82,22] | 98 % | 0 | ~15 s |
| Gemma 4 E2B d'origine Q4_0 | Q8_0 | 62 % [48,2 ; 74,1] | 84,3 % [73,94 ; 92,88] | 86 % | 2 | ~16 s |

Temps par image : durée de chaque étape dans `logs/run_after_reboot.log`, divisée par 50. Ce temps
comprend le rechargement du modèle par `llama-mtmd-cli` à chaque image.

- **Avec l'ancien mmproj, le nouveau prétraitement redonne exactement le score de la [section 3](#3-gguf-avec-llamacpp)** pour
  SmolVLM (94 %, mêmes 3 erreurs). Gemma QAT et Gemma d'origine en Q4_0 retrouvent aussi leurs scores
  publiés, 0 % et 62 %.
- **Le mmproj à 1024 px supprime les 2 FEN tronqués et rend SmolVLM environ 3 fois plus rapide.**
  L'erreur restante (un pion en trop) est aussi faite par Q4_K_M. Le gain de 94 à 98 % ne représente que
  **2 images** et **les IC se chevauchent** : n = 50 ne permet pas de conclure à une meilleure précision.
  SmolVLM Q4_K_M n'a pas été réévalué avec ce mmproj.
- **Gemma QAT Q4_0 reste à 0 %** avec un prétraitement aligné : **le prétraitement n'est pas en cause.**
  Sur les cases occupées, sa précision est de 22 % et son rappel de 13 %. Il reste la quantisation Q4_0 du
  texte, ou son exécution dans llama.cpp.
- Gemma d'origine en Q4_0 : 62 % comme publié. Le nouveau script signale 2 sorties tronquées, auxquelles il
  manque une rangée.
- Abstention (`validate.py`) : SmolVLM avec le mmproj à 1024 px accepte 98 % des réponses et les acceptées
  sont toutes exactes. Gemma QAT Q4_0 n'en accepte que 18 %, toutes fausses.

## 13. SmolVLM à 512 px sans découpage (03/12/2026)

But : réduire le coût de l'encodeur d'image sur le téléphone. `configs/smolvlm_256m_512.yaml` est une copie
de `configs/smolvlm_256m.yaml` avec `longest_edge: 512`, `do_image_splitting: false` et un autre
`run_name` ; tout le reste est identique (mêmes 10 000 images Kaggle, LoRA r64, LR, 1 epoch, graine).
Sous HF, l'image n'est plus découpée : **1 image de 64 tokens au lieu de 5 images (4 tuiles + 1 vue
globale) et 320 tokens** ; prompt de 76 tokens au lieu de 342. Run `smolvlm-256m-fen512_20261203-0744` :
11 min d'entraînement, 1,2 Go de VRAM au maximum.

| Modèle | Évaluation | Exact | Cases | Temps |
|---|---|---|---|---|
| 1024 px (`..._20261109-0943`) | HF, val n = 500 | 99,4 % | 99,60 % | 2,6 s/image (GPU) |
| **512 px** | HF, val n = 500 | **99,4 %** | 99,60 % | 2,4 s/image (GPU) |
| 1024 px, Q8_0 | GGUF, val n = 50 ([section 10](#10-réévaluation-gguf-avec-le-prétraitement-aligné-02122026)) | 98 % | 98,0 % | serveur VM : 9,8 s |
| **512 px, Q8_0** | GGUF, val n = 50 | **98 %** [89,5 ; 99,6] | 99,97 % | **serveur VM : 4,1 s** (p90 4,2 s) |
| **512 px, Q4_K_M** | GGUF, val n = 50 | **98 %** [89,5 ; 99,6] | 99,97 % | **serveur VM : 4,1 s** (p90 4,3 s) |
| **512 px, Q8_0, patch 1 passe** | GGUF, val n = 50 | **100 %** [92,9 ; 100] | 100 % | **serveur VM : 2,2 s** (p90 2,3 s) |
| **512 px, Q4_K_M, patch 1 passe** | GGUF, val n = 50 | **100 %** [92,9 ; 100] | 100 % | **serveur VM : 2,2 s** (p90 2,3 s) |

Serveur VM : `phone_bench.py` sur `outputs/pixel_bundle_512` (mêmes 50 images que `outputs/pixel_bundle`),
CPU de la VM, 2 threads, mode serveur.

- **Même précision, environ 2,4 fois plus rapide sur la VM.** Sous HF, 494 prédictions sur 500 sont
  identiques à celles du modèle 1024 px ; chacun fait 3 erreurs, jamais sur les mêmes images.
- **Écart HF / llama.cpp à connaître :** pour ce type de projecteur (Idefics3), llama.cpp ajoute toujours
  une vue globale aux tuiles, même quand l'image tient dans une seule tuile. Le mmproj (`preproc_image_size
  = 512`) produit donc **2 passes d'encodeur et 128 tokens d'image** (prompt de 153 tokens), alors que le
  modèle a été entraîné avec une seule image de 64 tokens. La précision n'en souffre pas sur ces 50 images,
  mais la moitié de l'encodage est redondante.
- **Patch « 1 passe »** : `patches/llama.cpp-5f83714-idefics3-onepass.patch` (16 lignes ajoutées, sur le commit
  `5f83714`). Quand l'image tient dans une seule tuile, llama.cpp n'encode plus que l'image globale, avec
  les mêmes tokens que transformers (`<fake_token_around_image><global-img>` + 64 tokens d'image, sans la
  ligne vide qui sépare d'habitude les tuiles de la vue globale). Les images plus grandes que la tuile ne
  changent pas. Copie patchée sur la VM : `~/llama.cpp-onepass` (les builds existants ne sont pas
  touchés). Résultat : **1 passe d'encodeur, prompt de 86 tokens au lieu de 153, 2,2 s par image sur la
  VM au lieu de 4,1 s**, et 50/50 exacts au lieu de 49/50. Ce gain de 1 image n'est pas significatif
  (IC qui se chevauchent), mais le format est désormais celui de l'entraînement.
- Binaires Android avec le patch (CPU, et Vulkan) : `~/llama.cpp-onepass/stripped/` sur la VM. Testés
  sur le téléphone en [section 15](pixel_results.md#15-pixel-8-pro--smolvlm-512-px-avec-le-patch-1-passe-cpu-et-gpu-vulkan-03122026).
- Taille : LLM 125 Mo (Q4_K_M) ou 175 Mo (Q8_0), mmproj Q8_0 104 Mo.
- Téléphone : **mesuré en [section 15](pixel_results.md#15-pixel-8-pro--smolvlm-512-px-avec-le-patch-1-passe-cpu-et-gpu-vulkan-03122026)** (6,5 s par image sur le CPU, 4,3 s sur le GPU avec le patch). Avant la mesure (téléphone indisponible) : Le bundle `outputs/pixel_bundle_512` est prêt, avec
  `SHA256SUMS`. Estimation par le nombre de passes d'encodeur, dans les conditions de la [section 12](pixel_results.md#12-pixel-8-pro--smolvlm-1024-px-sur-le-cpu-du-téléphone-03122026) :
  environ 13 à 15 s par image sur le CPU du Pixel sans le patch (5 → 2 passes), environ 7 s avec le patch
  (1 passe). Non mesuré.
- Build Android avec le backend **Vulkan** (même commit, API 33, CPU en repli) : `~/llama.cpp-android-vulkan`
  sur la VM, en-têtes Khronos Vulkan-Headers v1.3.275 en local, en-têtes SPIR-V du NDK. Testée sur le
  téléphone avec le patch en [section 15](pixel_results.md#15-pixel-8-pro--smolvlm-512-px-avec-le-patch-1-passe-cpu-et-gpu-vulkan-03122026).

## 14. Gemma 4 E2B en GGUF K-quant avec imatrix (03/12/2026)

Modèle : **`gemma4-e2b-fen_20261109-0759`**, le run de la [section 1](evaluation.md#1-entraînement-et-test-sur-kaggle) (97,7 % sur le test Kaggle,
n = 1 000). LoRA fusionnée à la main (`scripts/merge_lora_manual.py`, 319 paires), conversion bf16 puis
`llama-quantize` avec une **imatrix**. Les embeddings de tokens et la sortie restent en Q8_0.

**Limite de l'imatrix :** `llama-imatrix` ne lit que du texte à ce commit. Elle a été calculée sur
**100 exemples d'entraînement** (jamais val ni test), au format du template de chat (prompt + FEN cible),
**sans les tokens d'image**. Les activations des tokens d'image n'y sont donc pas représentées.

Évaluation : `scripts/eval_gguf.py`, **val Kaggle n = 50** (mêmes images que les sections [3](#3-gguf-avec-llamacpp) et [10](#10-réévaluation-gguf-avec-le-prétraitement-aligné-02122026)),
mmproj Q8_0, `--image-min-tokens 256 --image-max-tokens 256`, CPU de la VM, **4 threads** (les sections 3
et 10 utilisent 2 threads). Temps par image : `llama-mtmd-cli` recharge le modèle à chaque image.

| Quant | Taille LLM | Taille avec mmproj Q8_0 | Exact [IC 95 %] | Cases | Temps/image |
|---|---|---|---|---|---|
| Q4_0, sans imatrix (run 1447, [section 3](#3-gguf-avec-llamacpp)) | 3,35 Go | 3,91 Go | 62 % [48,2 ; 74,1] | 82,7 % | ~16 s (2 threads) |
| Q8_0 (run 1447, [section 3](#3-gguf-avec-llamacpp)) | 4,95 Go | 5,50 Go | 98 % [89,5 ; 99,6] | 99,97 % | — |
| **Q4_K_M + imatrix** | 4,08 Go | 4,64 Go | **98 %** [89,5 ; 99,6] | 99,97 % | 10,8 s |
| Q5_K_M + imatrix | 4,28 Go | 4,84 Go | 96 % [86,5 ; 98,9] | 99,91 % | 9,7 s |
| Q6_K + imatrix | 4,50 Go | 5,05 Go | 100 % [92,9 ; 100] | 100 % | 9,8 s |
| **Q4_K_M + imatrix, embeddings par couche en Q4_K** | **2,91 Go** | **3,47 Go** | **98 %** [89,5 ; 99,6] | 99,97 % | 10,5 s |
| Run img70 (64 tokens d'image), Q4_K_M + imatrix ple4, mmproj sans audio | 2,91 Go | 3,14 Go | 96 % [86,5 ; 98,9] | 97,97 % | 6,0 s |

- **Avec l'imatrix (et des embeddings en Q8_0), Gemma en 4 bits garde sa précision** : 98 % contre 62 %
  pour l'ancien Q4_0. Les écarts entre 96, 98 et 100 % ne représentent que 1 ou 2 images : **n = 50 ne
  permet pas de classer les trois K-quants**. Les deux changements (imatrix, embeddings en Q8_0) ont été
  faits ensemble : leur effet respectif n'est pas isolé.
- **La taille est dominée par les embeddings par couche** (`per_layer_token_embd`, 8 960 × 262 144) :
  2,5 Go en Q8_0 à eux seuls. C'est pourquoi Q4_K_M dépasse 4 Go. **Les passer en Q4_K ramène le
  modèle à 2,91 Go (3,47 Go avec le mmproj) sans perte mesurable sur ces 50 images** (98 %, mêmes cases).
  C'est le candidat pour le téléphone. Les embeddings de tokens et la sortie restent en Q8_0.
- **Coût de l'image** : 256 tokens d'image, **1 seule passe d'encodeur**, environ 4,4 s d'encodage sur la VM
  (4 threads) pour une image.
- **Run img70** (05/12/2026, `gemma4-e2b-fen-img70_20261205-0259`, réentraîné à 64 tokens d'image,
  [section 1](evaluation.md#1-entraînement-et-test-sur-kaggle)) : même chaîne (`scripts/gemma_img70_pipeline.sh`,
  même fichier de calibration de l'imatrix), mesuré par `scripts/eval_image_budget.sh` avec
  `--image-min-tokens 70 --image-max-tokens 70` (64 tokens), mêmes conditions que les autres lignes. 48/50, une
  des deux erreurs est une FEN invalide ; l'écart avec 98 % (1 image) n'est pas significatif à n = 50. Le
  mmproj sans encodeur audio (`scripts/strip_mmproj_audio.py`, mêmes tenseurs de vision) fait 0,23 Go au lieu
  de 0,56. Encodeur 0,84 s au lieu de 4,4 s sur la VM. Sur le Pixel : 4,9 s par image
  ([pixel_kernels.md](pixel_kernels.md#19-résultats-sur-le-pixel-8-pro-05122026)).
- Pas encore mesuré : le mode serveur sur la VM. Le téléphone : [section 18](pixel_results.md#18-pixel-8-pro--gemma-4-e2b-q4_k_m-imatrix-ple4-cpu-et-gpu-vulkan-05122026).

### LiteRT-LM : faisabilité (sans installation)

- **La LoRA du run 0759 modifie la tour vision** : 114 des 319 paires LoRA sont côté vision (couches de
  l'encodeur `vision_tower.encoder.layers.*`, `vision_tower.patch_embedder.input_proj`,
  `embed_vision.embedding_projection`). Il faut donc exporter **notre** encodeur, pas réutiliser celui du
  modèle publié par Google.
- Le modèle fusionné (`merged_bf16`, 9,6 Go, hors git) est un `Gemma4ForConditionalGeneration` standard au
  format safetensors HF.
- D'après la documentation Google (non vérifié en pratique), `litert-torch export_hf` accepte un dossier
  safetensors local, et Gemma 4 fait partie des architectures dont l'encodeur d'image s'exporte
  (`--task=image_text_to_text --export_vision_encoder`), avec par défaut des poids int8 dynamiques. La
  conversion paraît donc possible. Elle demande d'installer `litert-torch-nightly` (non fait).
