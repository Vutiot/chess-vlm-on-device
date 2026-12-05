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
```

Par défaut : 10 variantes x 2 tours x 5 images (10 images par variante), ordre inversé au 2e tour,
refroidissement avant chaque run (au moins 60 s, puis statut thermique 0 et batterie <= 36 °C, 10 min au
plus). Durée estimée : 2 à 3 h. Ensuite, si `bin/prof/` est présent : une image avec le serveur de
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

Formes de `test-backend-ops` (`MUL_MAT(m, n, k)`, poids m x k, n tokens) : encodeur Q8_0 et F16,
768x768, 3072x768 et 768x3072 avec n = 2304 (256 tokens d'image) et 576 (64 tokens) ; LLM Q4_K / Q6_K
6144x1536, 1536x6144, 2048x1536, 256x1536, 1536x2048, `per_layer_model_proj` 8960x1536 en BF16 et F16,
sortie 262144x1536 en Q8_0, avec n = 1, 4, 8, 9, 13, 16, 64, 256 ; CLAMP f32 [768 ou 3072, 2304 ou 576].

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
