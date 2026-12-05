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
