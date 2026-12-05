# Pixel 8 Pro : phase 0 de la piste noyau (mesures, 05/12/2026)

Avant d'écrire un noyau, mesurer sur le téléphone ce qui coûte vraiment, et ce que les options existantes de
llama.cpp changent déjà. Rien de ce qui suit ne modifie un calcul : seulement des options, des variables
d'environnement et un binaire de profilage.

## Le pack

| Élément | Où | Rôle |
|---|---|---|
| `scripts/pixel/phone_ab.py` | copié dans le bundle | enchaîne les variantes A/B depuis le PC, puis les passes de profilage |
| `scripts/pixel/phone_bench_adb.py` | copié dans le bundle | options `--server-extra`, `--env`, `--tag`, `--mmproj`, `--server-bin` |
| `patches/llama.cpp-5f83714-vk-profiling.patch` | sur `5f83714` + patch 1 passe | retire l'assertion qui fait planter `GGML_VK_PERF_LOGGER=1` à ce commit, affiche la ligne `ggml_vulkan: 0 = ...` (fp16, int dot, matrix cores, taille de warp) au niveau INFO, ajoute nos formes à `test-backend-ops perf` (`I2F_PERF_SHAPES=1`) |
| `scripts/pixel/build_android_vkprof.sh` | VM | compile, dans un worktree séparé (`~/llama.cpp-vkprof`), `llama-server` et `test-backend-ops` Vulkan et `test-backend-ops` CPU pour Android |
| `scripts/pixel/add_ab_pack.py` | VM | ajoute scripts, `bin/prof/` et un mmproj F16 (sans audio) à un bundle existant, réécrit `SHA256SUMS` |
| `scripts/strip_mmproj_audio.py` | VM | mmproj sans l'encodeur audio : 227 Mo au lieu de 557 en Q8_0 (369 Mo en F16), mêmes tenseurs vision, même sortie |

## Lancer (PC Windows, dossier du bundle, téléphone branché)

```bat
python phone_ab.py --list
python phone_ab.py --label "USB, batterie 80 %"
python phone_ab.py --label "USB, batterie 80 %" --then ..\pixel_bundle_512   (Gemma puis SmolVLM, une session)
```

Le script affiche d'abord la durée estimée : Gemma (`pixel_bundle_gemma_ple4`) 2,3 h avec profilage,
SmolVLM (`pixel_bundle_512`) 1,4 h, les deux enchaînés 3,7 h (`test-backend-ops` n'est lancé qu'une fois : il
contient les formes des deux modèles). `--only` ne s'applique qu'au premier bundle. Chaque bundle a son
dossier sur le téléphone (`/data/local/tmp/i2f_gemma`, `/data/local/tmp/i2f_smol512`). Chaque run vérifie le
nombre de tokens du prompt (278 pour Gemma à 256 tokens d'image, 86 pour img70 et pour SmolVLM avec le patch
1 passe) et affiche `!! WARNING` sinon (binaire sans le patch 1 passe, budget d'image ignoré).

Par défaut : 12 variantes Gemma (9 SmolVLM) x 2 tours x 5 images (10 images par variante), ordre inversé au 2e tour,
refroidissement avant chaque run (au moins 60 s, puis statut thermique 0 et batterie <= 36 °C, 10 min au
plus). Ensuite, si `bin/prof/` est présent : une image avec le serveur de
profilage (capacités Vulkan), 2 images avec `GGML_VK_PERF_LOGGER=1`, puis `test-backend-ops perf -o MUL_MAT,CLAMP`
sur Vulkan et sur CPU. Résultats : `results/ab/<date>/` (`ab_summary.json` / `.csv`, `vulkan_caps.txt`,
`test_backend_ops_*.txt`) et un dossier par run dans `results/phone/`.

| Variante | Arguments | Question |
|---|---|---|
| `ref` | réglages du bundle | référence |
| `nockpt` | `--ctx-checkpoints 0` | le point de reprise SWA coûte-t-il les 0,48 s mesurées ? |
| `mmproj_f16` | mmproj F16 | la déquantification Q8_0 pèse-t-elle dans l'encodeur ? |
| `no_coopmat` | `GGML_VK_DISABLE_COOPMAT=1` | le Mali utilise-t-il des matrix cores ? |
| `no_intdot` | `GGML_VK_DISABLE_INTEGER_DOT_PRODUCT=1` | le chemin int8 (MMVQ/MMQ) est-il actif, et meilleur ? |
| `force_mmvq` | `GGML_VK_FORCE_MMVQ=1` | int8 aussi pour la génération à 1 token |
| `no_fusion` | `GGML_VK_DISABLE_FUSION=1` | ce que rapportent les fusions existantes |
| `ub8` | `-ub 8` | texte en matrice x vecteur (lots <= 8), image découpée |
| `fa_off` | `-fa off` | flash attention du LLM |
| `hybrid` | `-ngl 0 --no-host` | encodeur sur le GPU, LLM sur le CPU |
| `split` | `-dev none -mmdev Vulkan0` | encodeur sur le GPU, LLM sur le CPU dans des tampons CPU ordinaires (le `-ngl 0` du 03/12 laissait les poids dans un tampon hôte Vulkan, lu très lentement par le CPU) |
| `cpu` (SmolVLM) | build CPU seule | le CPU au même refroidissement que les runs GPU (2,2 s de prompt et 161 tok/s sur le run écarté du 03/12, téléphone froid) |
| `tokembd_q6k`, `tokembd_q4k` | GGUF ple4 avec `token_embd` (liée à la sortie) en Q6_K / Q4_K au lieu de Q8_0 | la tête de sortie (262144 x 1536, ~400 Mo lus par token) domine-t-elle la génération ? |

### SmolVLM 512 px (`pixel_bundle_512`, famille `smolvlm512`)

Mêmes variantes, sauf `nockpt` (SmolLM2 n'a pas de SWA : le serveur ne crée aucun point de reprise,
`server-context.cpp` ne le fait que pour les modèles SWA ou récurrents), `fa_off` et les `tokembd_*` ;
en plus `model_q8_0` (GGUF Q8_0 du bundle contre Q4_K_M, qui est surtout du Q5_0). Le bundle du 03/12 n'avait
pas de binaire : `add_ab_pack.py` y ajoute les builds 1 passe des runs du 03/12 (`bin/cpu`, `bin/vulkan`),
le log serveur en `-lv 4` (temps par étape : encodage, décodage image, prefill texte) et le mmproj F16 (190 Mo).
Le serveur de profilage contient le patch 1 passe (worktree de `cbdc86b`, fichier identique vérifié).

Ce qu'on sait déjà des 4,3 s (médianes Vulkan du 03/12, 50 images, sans `-lv 4`) : prompt 2,88 s (86 tokens),
génération 1,17 s (~33 tokens, 26 tok/s), le reste en HTTP et décodage PNG. Sur CPU : prompt 5,98 s,
génération 0,32 s (104 tok/s). D'après les FLOPs (SigLIP 12 couches, d 768, 1024 patches, ~0,2 TFLOP, contre
~0,02 TFLOP pour 86 tokens de SmolLM2), l'encodeur fait environ 2,4 à 2,6 s des 2,88 s. La génération GPU 4 fois
plus lente que le CPU pour un modèle de 135 M (30 couches, d 576) indique un coût fixe par dispatch sur le Mali
plutôt qu'un coût de calcul : à vérifier avec le perf logger et `force_mmvq` / `no_fusion`.

Formes de `test-backend-ops` (`MUL_MAT(m, n, k)`, poids m x k, n tokens) : encodeur Q8_0 et F16,
768x768, 3072x768 et 768x3072 avec n = 2304 (256 tokens d'image) et 576 (64 tokens) ; LLM Q4_K / Q6_K
6144x1536, 1536x6144, 2048x1536, 256x1536, 1536x2048, `per_layer_model_proj` 8960x1536 en BF16 et F16,
sortie 262144x1536 en Q8_0, avec n = 1, 4, 8, 9, 13, 16, 64, 256 ; CLAMP f32 [768 ou 3072, 2304 ou 576].
SmolVLM : encodeur Q8_0 et F16 768x768, 3072x768, 768x3072 avec n = 1024, projecteur 576x12288 avec n = 64 ;
SmolLM2 Q5_0 576x576, 192x576, 1536x576, Q4_K / Q6_K 576x1536, Q8_0 576x576, 1536x576, 576x1536 avec
n = 1, 22, 64, 86, et sortie 49280x576 Q8_0 avec n = 1.

## llama.cpp en amont après `5f83714` (vérifié le 05/12/2026, 34 commits sur `ggml-vulkan`)

- **Aucun réglage spécifique ARM/Mali** dans `ggml-vulkan` (pas de `VK_VENDOR_ID_ARM`), ni avant ni après.
- `ae81d7f` *vulkan: hoist K-quant dequant in mul_mat_vecq* (#31022) : touche le chemin int8 matrice x
  vecteur des K-quants, donc notre génération Q4_K si le Mali a l'int8.
- `8f24c22` *enable split-K for GQA batches above the tile row count* (#32097), `2f94007` *fold verify
  tokens and GQA heads into one flash-attention row tile* (#30190), `c17655b` (FA kv rows) : attention du LLM.
- `62d6c8c` *ggml: allow input async copies* (#30685) : copies d'entrée asynchrones (nos embeddings par
  couche partent de l'hôte à chaque lot).
- `e5cd6e3` soft_max / sum_rows sur lignes courtes, `3e23348` CONV_2D/3D : sans effet attendu ici.
- Fusions : rien de nouveau côté Vulkan pour CLAMP ou les linéaires « clippables » de Gemma 4
  (`7d58ebd` remplace un clamp par un biais dans topk_moe, sans rapport).
- L'assertion du perf logger (`GGML_ASSERT(ctx->compute_ctx.expired())`) est toujours là en amont.
- `mul_mat_vec_max_cols` vaut toujours 8.

## Résultats de la phase 0 (Pixel 8 Pro, 05/12/2026)

Bundles `pixel_bundle_512` (SmolVLM 512 px + patch 1 passe, Q4_K_M, mmproj Q8_0) et `pixel_bundle_gemma_ple4`
(Gemma 4 E2B Q4_K_M imatrix ple4, 256 tokens d'image), téléphone branché en USB, `llama-server` 4 threads,
refroidissement avant chaque run (voir plus haut). Résultats bruts (hors git) :
`outputs/pixel_bundle_512/results/ab/20261205-044810` (premier essai, 5 images, 5 variantes) et
`.../ab/20261205-051344` (10 images par variante, 2 tours de 5, ordre inversé), `outputs/pixel_bundle_gemma_ple4/results/ab/20261205-055236`
(5 images par variante, un tour). Toutes les variantes : **10/10 (SmolVLM) et 5/5 (Gemma) exacts**.

### Capacités Vulkan du Mali-G715

```
ggml_vulkan: 0 = Mali-G715 (Mali-G715) | uma: 1 | rebar: 1 | fp16: 1 | bf16: 0 | fp4: 0 | warp size: 16 | shared memory: 32768 | int dot: 0 | matrix cores: none
```

Pas de produit scalaire entier ni de matrix cores : `no_coopmat`, `no_intdot` et `force_mmvq` ne changent rien
(mêmes shaders, écarts dans le bruit). Le bf16 n'est pas natif (les poids `per_layer_model_proj` BF16 de Gemma
passent par une conversion). Le levier, c'est l'écriture de shaders adaptés à un warp de 16, 32 Ko de shared
memory et le fp16 scalaire / vec2.

### SmolVLM 512 px (`20261205-051344`, 10 images par variante, médianes en ms)

| Variante | Total | Encodeur | Décodage image | Prefill texte | Génération |
|---|---|---|---|---|---|
| **`cpu` (build CPU seule)** | **2 654** | 1 769 | 228 | 250 | 207 |
| `split` (`-dev none -mmdev Vulkan0`) | 3 493 | 2 467 | 382 | 261 | 204 |
| `ub8` | 4 306 | 2 496 | 285 | 172 | 1 121 |
| `force_mmvq` | 4 345 | 2 494 | 44 | 320 | 1 227 |
| `no_fusion` | 4 366 | 2 491 | 45 | 320 | 1 264 |
| `model_q8_0` | 4 391 | 2 493 | 39 | 342 | 1 266 |
| `ref` (tout Vulkan, `-ngl 99`) | 4 391 | 2 494 | 46 | 316 | 1 277 |
| `no_coopmat` | 4 405 | 2 512 | 42 | 327 | 1 274 |
| `no_intdot` | 4 447 | 2 498 | 45 | 312 | 1 296 |
| `mmproj_f16` | 4 896 | 3 164 | 41 | 314 | 1 123 |
| `hybrid` (`-ngl 0 --no-host`) | 4 901 | 2 494 | 786 | 666 | 757 |

Le premier essai (`20261205-044810`, 5 images) donne les mêmes ordres : cpu 2 667, split 3 539, ref 4 422,
mmproj_f16 5 100.

- **Le meilleur réglage du téléphone est maintenant le tout-CPU : 2,65 s par image** (10/10), contre 4,39 s
  tout-Vulkan dans la même session. Les 6,5 s CPU du 03/12 ([section 15](pixel_results.md#15-pixel-8-pro--smolvlm-512-px-avec-le-patch-1-passe-cpu-et-gpu-vulkan-03122026))
  venaient d'un téléphone chaud : avec le refroidissement, l'encodeur CPU passe à 1,77 s.
- **Sur le Mali, l'encodeur est plus lent que sur le CPU** (2,49 s contre 1,77 s). La génération GPU coûte
  1,28 s contre 0,21 s sur CPU (coût fixe par dispatch, ~33 tokens).
- **`split` (encodeur GPU, LLM CPU) = 3,49 s** : génération CPU (0,20 s), mais l'encodeur GPU reste à 2,47 s.
  Avec un encodeur Vulkan sous 1,2 s, `split` passerait vers 2,2 s et battrait le tout-CPU : c'est l'objectif des
  noyaux a et b ci-dessous.
- Le mmproj F16 est plus lent que le Q8_0 (3,16 s contre 2,49 s) : le MUL_MAT f16 du Mali est moins bon que le
  q8_0 (voir `test-backend-ops`), ce n'est pas la déquantification qui coûte.

### Gemma 4 E2B ple4 (`20261205-055236`, 5 images par variante, médianes en ms)

| Variante | Total | Encodeur | Décodage image | Prefill texte | Génération |
|---|---|---|---|---|---|
| `split` | 19 695 | 10 977 | 2 535 | 3 169 | 2 883 |
| `fa_off` | 19 755 | **10 320** | 2 123 | 2 078 | 4 770 |
| `no_coopmat` | 19 860 | 11 028 | 1 770 | 2 184 | 4 532 |
| `force_mmvq` | 19 981 | 11 044 | 1 771 | 2 335 | 4 847 |
| `no_intdot` | 20 037 | 11 190 | 1 779 | 2 095 | 4 678 |
| `nockpt` | 20 092 | 11 021 | 1 986 | 2 056 | 4 834 |
| `ref` | 20 133 | 11 035 | 1 774 | 2 152 | 4 800 |
| `no_fusion` | 20 595 | 11 244 | 27 | 3 907 | 5 076 |
| `ub8` | 21 142 | 11 044 | 4 059 | 686 | 4 833 |
| `mmproj_f16` | 22 381 | 13 423 | 1 755 | 2 203 | 4 666 |
| `hybrid` | 54 492 | 11 095 | 13 469 | 6 860 | 20 917 |

- **Environ 20 s quelle que soit la variante** : aucune option existante ne débloque Gemma sur le Mali.
- **`fa_off` réduit l'encodeur de 0,7 s** (11,0 → 10,3 s) : le chemin sans flash attention (MUL_MAT + SOFT_MAX)
  bat le shader FA actuel sur les formes de la vision. Le shader FA est donc bien le premier poste à reprendre.
- `split` divise la génération par 1,7 (4,8 → 2,9 s) mais perd autant sur le décodage image et le prefill
  (embeddings par couche et 256 tokens d'image calculés sur CPU).
- `nockpt` : le point de reprise SWA ne coûte rien de mesurable.
- `no_fusion` : la frontière entre « décodage image » et « prefill » se déplace dans le log (27 ms / 3,9 s), le
  total ne bouge que de +0,5 s.
- Les variantes `tokembd_q6k` / `tokembd_q4k` n'ont pas tourné : les deux GGUF n'étaient pas dans la liste de
  copie vers le PC. `phone_ab.py` dit maintenant pourquoi une variante est sautée quand son GGUF est déclaré
  dans `bundle_info.json` mais absent du dossier. **À copier dans `pixel_bundle_gemma_ple4` sur le PC** avant la
  prochaine session (puis `python phone_ab.py --only tokembd_q6k,tokembd_q4k,ref`) :
  `gemma4-e2b-fen0759-q4_k_m-imat-ple4-teq6_k.gguf` (2,81 Go), `gemma4-e2b-fen0759-q4_k_m-imat-ple4-teq4_k.gguf`
  (2,71 Go), `bundle_info.json`, `SHA256SUMS`, `phone_ab.py`.

### Où passe le temps du GPU (`GGML_VK_PERF_LOGGER=1`, 1 image)

Runs `outputs/pixel_bundle_512/results/phone/20261205-055145_q4_k_m_vulkan_t4_perf_logger` et
`outputs/pixel_bundle_gemma_ple4/results/phone/20261205-064254_q4_k_m_ple4_vulkan_t4_perf_logger`
(`llama.log`). Le perf logger sérialise les dispatchs : les totaux sont un peu plus élevés que les runs A/B.

**Encodeur SmolVLM (SigLIP, 12 couches, 1 024 patches) : 2 453 ms**

| Opération | Appels | Total (ms) | Part | GFLOPS |
|---|---|---|---|---|
| FLASH_ATTN_EXT 64 x 1024 x 12 têtes, non causal | 12 | 643 | 26 % | 60 |
| MUL_MAT q8_0 768x768, n 1024 (q, k, v, o) | 48 | 588 | 24 % | 99 |
| MUL_MAT q8_0 768x3072 (k 3072), n 1024 (FFN down) | 12 | 580 | 24 % | 100 |
| MUL_MAT q8_0 3072x768, n 1024 (FFN up) | 12 | 507 | 21 % | 114 |
| ADD | 123 | 48 | 2 % | |
| MUL_MAT f16 (patch embedding) | 1 | 26 | 1 % | 47 |
| GELU, MUL_MAT projecteur 576x12288 n 64, NORM, CPY, MUL | | 74 | 3 % | |

**Encodeur Gemma (12 têtes, 16 couches, 2 304 patches) : 11 004 ms**

| Opération | Appels | Total (ms) | Part | GFLOPS |
|---|---|---|---|---|
| FLASH_ATTN_EXT 64 x 2304 x 12 têtes, non causal | 16 | 4 222 | 38 % | 62 |
| MUL_MAT q8_0 3072x768, n 2304 (FFN gate/up) | 32 | 3 024 | 27 % | 115 |
| MUL_MAT q8_0 768x768, n 2304 (q, k, v, o) | 64 | 1 559 | 14 % | 111 |
| MUL_MAT q8_0 768x3072, n 2304 (FFN down) | 16 | 1 553 | 14 % | 112 |
| CLAMP (linéaires « clippables ») | 226 | 291 | 3 % | |
| RMS_NORM (+ MUL, ADD, ROPE), ROPE, GLU, CPY, f16 patch embedding | | 355 | 3 % | |

**Gemma, côté LLM** : décodage des 256 tokens d'image 3 190 ms (MUL_MAT q4_K 82-111 GFLOPS, q6_K 45-95,
`per_layer_model_proj` BF16 8960x1536 186 ms à 38 GFLOPS) ; prefill texte 13 tokens 502 ms (q4_K / q6_K à
n = 13 : 7 à 37 GFLOPS) ; génération ~106 ms par token, dont la tête de sortie Q8_0 262144x1536 22 ms (36 GFLOPS),
les matvec q6_K 1536x12288 8,5 ms (44 GFLOPS), et les petites matvec q4_K / q6_K (m = 256, 512) à 15-35 GFLOPS.

### `test-backend-ops perf` (téléphone, `outputs/pixel_bundle_512/results/ab/20261205-044810/test_backend_ops_*.txt`)

GFLOPS par forme (`MUL_MAT(m, n, k)`, poids m x k, n tokens), Vulkan contre CPU (4 threads) :

| Forme | Vulkan | CPU |
|---|---|---|
| q8_0 768x768, n 1024 | 98 | 48 |
| q8_0 3072x768, n 1024 | 112 | 57 |
| q8_0 768x3072, n 1024 | 99 | 52 |
| f16 768x768 / 3072x768 / 768x3072, n 1024 | 70 / 81 / 71 | 22 / 22 / 19 |
| q8_0 768x768 / 3072x768 / 768x3072, n 2304 | 110 / 115 / 111 | 65 / 75 / 68 |
| q8_0 768x768 / 3072x768 / 768x3072, n 576 | 69 / 99 / 74 | 64 / 73 / 61 |
| f16 768x768 / 3072x768 / 768x3072, n 2304 | 81 / 82 / 81 | 28 / 31 / 31 |
| q8_0 projecteur 576x12288, n 64 | 68 | 45 |

Falaise des K-quants dès n = 9 (Vulkan, GFLOPS) :

| Forme | n=1 | 4 | 8 | **9** | 13 | 16 | 64 | 256 |
|---|---|---|---|---|---|---|---|---|
| q4_K 6144x1536 | 77 | 57 | 76 | **26** | 37 | 44 | 101 | 111 |
| q4_K 1536x6144 | 79 | 57 | 75 | **24** | 32 | 38 | 97 | 97 |
| q4_K 2048x1536 | 67 | 52 | 71 | **19** | 29 | 35 | 87 | 87 |
| q4_K 256x1536 | 35 | 38 | 56 | **6** | 9 | 11 | 45 | 55 |
| q6_K 1536x6144 | **8,9** | 77 | 70 | **21** | 33 | 40 | 96 | 96 |
| q6_K 256x1536 | **5,9** | 26 | 35 | **4,8** | 6,9 | 8,6 | 41 | 48 |
| bf16 8960x1536 | **19** | 74 | 111 | **23** | 34 | 41 | 101 | 35 |
| f16 8960x1536 | 19 | 98 | 197 | 29 | 42 | 51 | 115 | 81 |
| q8_0 262144x1536 (sortie) | 36 | | | | | | | |

- n ≤ 8 passe par `mul_mat_vec` (`mul_mat_vec_max_cols` = 8), n ≥ 9 par le `mul_mm` générique, dont la tuile
  est trop grande pour quelques colonnes : 3 à 4 fois plus lent qu'à n = 8.
- La matvec q6_K à n = 1 (8,9 GFLOPS) est 9 fois plus lente qu'à n = 4 : le shader q6_K à une colonne est
  pathologique sur le Mali. Même chose pour BF16 et F16 à n = 1 (19 GFLOPS), et BF16 à n = 256 (35 GFLOPS).
- CLAMP : 16,5 GB/s sur Vulkan quelle que soit la forme, contre 41 GB/s sur CPU (bande passante du Mali
  mal exploitée par un shader élémentaire).
- Les mesures CPU des petites formes (n = 1 à 16) sont bruitées dans `test-backend-ops` (threads réveillés à
  chaque appel) et ne reflètent pas la génération CPU réelle de SmolLM2 (0,21 s pour ~33 tokens en A/B, contre
  1,28 s sur le Mali, où chaque dispatch coûte 20 à 90 µs).

### Ce que ça décide (noyaux, dans cet ordre)

1. **Flash attention de l'encodeur** (26 % de SmolVLM, 38 % de Gemma, 60 GFLOPS) : shader fp16 non causal pour
   head dim 64, warp 16, 32 Ko de shared memory, sans coopmat. Objectif ≥ 120 GFLOPS.
2. **MUL_MAT q8_0 (et f16) aux formes de l'encodeur** (69 % de SmolVLM, 55 % de Gemma, 98-115 GFLOPS) : tuiles
   réglées pour le Mali. Objectif au-delà de 110 GFLOPS partout. But combiné : encodeur SmolVLM Vulkan < 1,2 s.
3. **K-quants à n = 9-16 et matvec q6_K à n = 1** pour Gemma (prefill texte, génération).

Suite : [noyaux pour le Mali](pixel_kernels.md).
