# Pixel 8 Pro : noyaux Vulkan pour le Mali-G715 (05/12/2026)

Suite de la [phase 0](pixel_phase0.md#résultats-de-la-phase-0-pixel-8-pro-05122026) : l'encodeur de vision
passe 26 % (SmolVLM) à 38 % (Gemma) de son temps dans FLASH_ATTN_EXT à 60 GFLOPS, et presque tout le reste
dans des MUL_MAT q8_0 à 98-115 GFLOPS. Le Mali-G715 n'a ni matrix cores ni produit scalaire entier, son
warp fait 16 et sa shared memory 32 Ko. Objectif : encodeur SmolVLM Vulkan sous 1,2 s, pour que `split`
(encodeur GPU, LLM CPU) passe vers 2,2 s et batte le tout-CPU (2,65 s).

## Patchs

Sur `5f83714` + patch 1 passe + [`llama.cpp-5f83714-vk-profiling.patch`](../patches/llama.cpp-5f83714-vk-profiling.patch),
dans cet ordre, dans un worktree séparé (`~/llama.cpp-mali`, `~/llama.cpp-onepass` intact) :

| Patch | Contenu |
|---|---|
| [`llama.cpp-5f83714-mali-1-mm-tiles.patch`](../patches/llama.cpp-5f83714-mali-1-mm-tiles.patch) | tuiles de MUL_MAT depuis l'environnement, sans recompiler : `GGML_VK_MM_TILE=s\|m\|l` (tailles gardées), `GGML_VK_WT_{S,M,L}=bs,bm,bn,wm,wn,wmiter,tm,tn,warp` (tuile remplacée, refusée avec un message si incohérente) ; `I2F_PERF_SHAPES=1` vaut aussi en mode `test` de `test-backend-ops` |
| [`llama.cpp-5f83714-mali-2-fa.patch`](../patches/llama.cpp-5f83714-mali-2-fa.patch) | `flash_attn_mali.comp` et son branchement ; formes de l'attention de la vision dans `test-backend-ops` |

## a. Flash attention de l'encodeur (`flash_attn_mali.comp`)

Pris quand : pas de masque, ni sinks, ni ALiBi, ni softcap, K/V en F16, Q et sortie en F32, tête multiple de 32
et ≤ 128, au moins 64 lignes de requête (`GGML_VK_FA_MALI_MIN_ROWS`), shared memory suffisante. C'est le cas
des encodeurs SigLIP (SmolVLM) et Gemma 4 (attention non causale, K/V convertis en F16 par `mtmd-graph.cpp`),
jamais du LLM (masque causal).

Principe : un workgroup de 64 threads calcule Br lignes de requête d'une tête. Les threads forment une
grille 8 x 8 ; Q (déjà multiplié par l'échelle), le bloc de K, le bloc de V et P sont en shared memory, et
chaque phase (S = Q·Kᵀ, puis O += P·V) est un petit GEMM à tuiles de registres (4 lignes x 4 colonnes de S,
4 lignes x 8 valeurs de O par thread pour Br = Bc = 32). Le softmax est en ligne : le max par ligne passe par
3 `subgroupShuffleXor` entre les 8 threads d'une ligne (8 lanes consécutives, d'où un warp ≥ 8), la somme
reste partielle par thread jusqu'à la fin. Pas de coopmat, pas d'entiers.
Le shader générique de llama.cpp (Br 8, Bc 32, D_split 8) refait au contraire une réduction par shuffles de
chaque produit scalaire, lit K et V en mémoire globale pour 8 lignes seulement, et reste en fp32 parce que
`mtmd` demande `GGML_PREC_F32`.

Variantes (`GGML_VK_FA_MALI_PREC`) :

| Variante | Q·Kᵀ | softmax | P | O |
|---|---|---|---|---|
| `f32` (défaut, respecte `GGML_PREC_F32`) | fp32 | fp32 | fp32 | fp32 |
| `s16` | fp16 (accumulateurs f16vec2) | fp32 | fp16 | fp32 |
| `f16` | fp16 | fp32 | fp16 | fp16, comme le chemin `f16acc` amont |

Réglages : `GGML_VK_FA_MALI=0` (jamais), `1` (ARM seulement, défaut), `force` (tout GPU, pour les tests) ;
`GGML_VK_FA_MALI_TILE=Br,Bc` (multiples de 8, défaut 32,32 ; une tuile qui ne tient pas en shared memory
renvoie au chemin générique). Le serveur écrit `ggml_vulkan: Image2FEN FA path: prec ..., Br ..., Bc ...`
à la première utilisation.

**Correction (05/12)** : `test-backend-ops test -o FLASH_ATTN_EXT` avec `I2F_PERF_SHAPES=1` (tête 64, 12 têtes,
1 024 / 2 304 / 576 patches, Q permutée comme dans `mtmd-graph.cpp` ; plus 77 lignes x 100 KV, tête 128 avec
2 têtes Q par tête KV et 2 lots, tête 96) : **6/6 OK pour les 3 précisions x 5 tuiles (32,32 ; 16,32 ; 32,64 ;
64,32 ; 16,64), sur lavapipe (warp 8, 32 Ko de shared memory, comme le Mali) et sur la Quadro RTX 5000**
(NMSE < 5e-4 contre le CPU).

Vitesse indicative sur la Quadro (pas sur le Mali, qui seul compte), µs par appel :

| Chemin | 1 024 | 2 304 | 576 |
|---|---|---|---|
| générique (`GGML_VK_FA_MALI=0`, fp32) | 816 | 3 847 | 366 |
| Mali `f32` 32,32 | 1 150 | 5 200 | 415 |
| Mali `s16` 32,32 | 405 | 2 117 | 203 |
| Mali `f16` 32,32 | 337 | 1 748 | 173 |
| Mali `f16` 64,32 | 538 | 2 825 | 274 |

## b. MUL_MAT q8_0 et f16 de l'encodeur

Sur le Mali (warp 16, sans coopmat), la grande tuile par défaut (`l` : 128 x 128, 128 threads) donne 128
accumulateurs par thread, bien au-delà des 64 registres d'un thread Valhall à pleine occupation : c'est la
première piste. Le patch 1 permet de balayer les tuiles sur le téléphone sans recompiler ; le script de
mesure essaie `s`, `m`, `l` et six tuiles `l` de 32 ou 64 accumulateurs (correction sur le téléphone, puis
vitesse), et garde la plus rapide.

## Mesure sur le téléphone : `phone_kernels.py`

Build : `scripts/pixel/build_android_mali.sh` (binaires `*-vulkan-mali` dans `~/llama.cpp-mali/stripped`), puis
`python scripts/pixel/add_ab_pack.py outputs/pixel_bundle_512 --mali-dir ~/llama.cpp-mali/stripped`
(`bin/mali/` et `phone_kernels.py` dans le bundle, `SHA256SUMS` réécrit). Depuis le dossier du bundle sur le PC :

```bat
python phone_kernels.py --label "USB, batterie 80 %"
```

1. `tbo` : pour chaque configuration (16 de FA, 10 de MUL_MAT), `test-backend-ops test` (correction contre le
   CPU du téléphone) puis `perf` sur les formes de l'encodeur ; garde la plus rapide de chaque op parmi les
   correctes (`results/kernels/<date>/tbo_summary.json`, `choice.json`).
2. `bench` : 5 variantes x 2 tours x 5 images (n = 10), refroidissement comme `phone_ab.py` : `mali_base`
   (nouveau binaire, noyaux coupés), `fa`, `fa_mm`, `split_fa_mm`, `cpu`.
3. `val50` : la variante la plus rapide à 10/10 sur les 50 images.

`--only tbo` (environ 25 min), `--only bench,val50 --fa "..." --mm "..."` pour imposer un choix.
