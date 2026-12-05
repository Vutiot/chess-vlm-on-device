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
| [`llama.cpp-5f83714-mali-3-mmv16.patch`](../patches/llama.cpp-5f83714-mali-3-mmv16.patch) | `mul_mat_vec` jusqu'à 16 colonnes sur les GPU ARM (`GGML_VK_MMV_MAX_COLS`), groupe de travail de la matvec forçable (`GGML_VK_DMMV_WG`) |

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

## c. K-quants à n = 9-16 et matvec q6_K à n = 1 (Gemma)

La falaise de la phase 0 (q4_K / q6_K / BF16 3 à 4 fois plus lents à n = 9 qu'à n = 8) vient du seuil
`mul_mat_vec_max_cols` = 8 : au-delà, llama.cpp passe au `mul_mm` générique, dont la plus petite tuile
(32 x 32) ne fait que 9 à 16 colonnes de travail. Le patch 3 monte ce plafond à 16 (taille des tableaux de
pipelines) et garde 16 colonnes sur `mul_mat_vec` sur les GPU ARM (8 ailleurs, comportement amont ;
`GGML_VK_MMV_MAX_COLS=1..16` pour forcer). Le shader `mul_mat_vec` prend déjà le nombre de colonnes en
constante de spécialisation : pas de nouveau shader, seulement des pipelines de plus.

Pour la matvec q6_K à n = 1 (8,9 GFLOPS dans `test-backend-ops`, 9 fois moins qu'à n = 4, même pipeline
à `NUM_COLS` près), rien dans le choix du pipeline n'explique l'écart ; le patch ajoute `GGML_VK_DMMV_WG=small|large`
(un sous-groupe de 16 threads, défaut sur le Mali, ou 4 sous-groupes avec réduction hybride) pour le mesurer.

**Correction (05/12)** : formes des LLM (q4_K, q6_K, q5_0, q8_0, BF16, F16 ; n = 1, 4, 8, 9, 13, 16, 64, 256)
avec `I2F_PERF_SHAPES=1` : 125/125 OK sur lavapipe et 126/126 sur la Quadro, avec 16 et avec 8 colonnes.
Suite `MUL_MAT` amont complète (`test -o MUL_MAT`, tous types, n jusqu'à 16 et au-delà) avec 16 colonnes sur la Quadro : 2 604/2 604 OK. `GGML_VK_DMMV_WG=small` et `large` : 63/63 OK sur lavapipe, 64/64 sur la Quadro (n = 1 à 16).

Vitesse sur la Quadro (µs, 8 → 16 colonnes) : q4_K 1536x6144 n = 9 / 13 / 16 : 371 → 117 / 203 / 244 ;
q6_K 256x1536 n = 9 : 109 → 13 ; q6_K 1536x6144 n = 16 : 438 → 424 ; mais q4_K 6144x1536 n = 13 / 16 :
117 / 118 → 213 / 271 et BF16 8960x1536 n = 16 : 221 → 566 (la matvec à 16 colonnes manque de registres sur
la Quadro). Sur le Mali, où la falaise est bien pire (`mul_mm` 3 à 4 fois plus lent), 16 devrait gagner, mais
c'est le téléphone qui tranche : `phone_kernels.py` essaie 8, 12 et 16 colonnes et la grande matvec.

## Mesure sur le téléphone : `phone_kernels.py`

Build : `scripts/pixel/build_android_mali.sh` (binaires `*-vulkan-mali` dans `~/llama.cpp-mali/stripped`), puis
`python scripts/pixel/add_ab_pack.py outputs/pixel_bundle_512 --mali-dir ~/llama.cpp-mali/stripped`
(`bin/mali/` et `phone_kernels.py` dans le bundle, `SHA256SUMS` réécrit ; fait aussi pour
`outputs/pixel_bundle_gemma_ple4`, où la matvec des LLM compte le plus). Depuis le dossier du bundle sur le PC :

```bat
python phone_kernels.py --label "USB, batterie 80 %"
```

1. `tbo` : pour chaque configuration (16 de FA, 10 de MUL_MAT de l'encodeur, 4 de matvec des LLM à n = 1-16),
   `test-backend-ops test` (correction contre le CPU du téléphone) puis `perf` sur les formes concernées ; garde la plus rapide de chaque op parmi les
   correctes (`results/kernels/<date>/tbo_summary.json`, `choice.json`).
2. `bench` : 5 variantes x 2 tours x 5 images (n = 10), refroidissement comme `phone_ab.py` : `mali_base`
   (nouveau binaire, noyaux coupés, matvec à 8 colonnes), `fa`, `fa_mm`, `split_fa_mm` (avec la matvec
   retenue), `cpu`.
3. `val50` : la variante la plus rapide à 10/10 sur les 50 images.

`--only tbo` (environ 30 min), `--only bench,val50 --fa "..." --mm "..." --mmv "..."` pour imposer un choix.

## 19. Résultats sur le Pixel 8 Pro (05/12/2026)

Bilan : **SmolVLM passe à 2,29 s par image** (encodeur sur le Mali avec nos noyaux, LLM sur le CPU), 50/50
sur val50, contre 2,62 s en tout-CPU et 4,18 s en tout-Vulkan. **Gemma 4 E2B à 64 tokens d'image (img70) passe
à 4,9 s** (10/10), contre 20,2 s à 256 tokens. Sur le Mali, la flash attention de l'encodeur va 2,7 fois plus
vite (formes de SmolVLM et de Gemma à 256 tokens), les MUL_MAT de l'encodeur 2,1 fois, la matvec des LLM 1,9 fois ; l'encodeur SmolVLM perd 47 %
(2,49 → 1,32 s). L'objectif fixé en tête (encodeur sous 1,2 s, `split` vers 2,2 s) est presque atteint.

Résultats bruts (hors git, `outputs/`) : `pixel_bundle_512/results/kernels/20261205-083704` (`tbo`, avec
`CRASH_DIAG.md`), `pixel_bundle_512/results/kernels/20261205-094327` (bench et val50),
`pixel_bundle_gemma_ple4_img70/results/img70_bench/20261205-104016` (Gemma img70, avec son script),
`pixel_bundle_gemma_ple4/results/ab/20261205-100533` (`tokembd`). Un dossier par run dans `results/phone/`
de chaque bundle. Conditions : téléphone sur l'USB du PC, batterie 54 → 58-59 %, refroidissement avant chaque
run comme `phone_ab.py`.

### Noyaux seuls : `test-backend-ops` sur le Mali-G715

Étape `tbo` de `phone_kernels.py` : chaque configuration passe d'abord `test` (correction contre le CPU du
téléphone), puis `perf` sur les formes de nos modèles (`I2F_PERF_SHAPES=1`). **Toutes les configurations sont
correctes** (FA 5/5, MUL_MAT 20/20, matvec 66/66 cas OK). GFLOPS = total des opérations / temps total des
formes mesurées (pondéré par le temps).

| Opération (formes) | Configuration | Temps total | GFLOPS | Gain |
|---|---|---|---|---|
| FLASH_ATTN_EXT de l'encodeur (tête 64, 12 têtes, 1 024 / 2 304 / 576 patches) | générique amont (`GGML_VK_FA_MALI=0`, fp32) | 331,8 ms | 62 | référence |
| | Mali `f32` 16,32 (meilleure tuile fp32) | 199,0 ms | 103 | ×1,7 |
| | Mali `s16` 32,32 | 142,7 ms | 144 | ×2,3 |
| | **Mali `f16` 32,32 (retenu)** | **125,5 ms** | **164** | **×2,6** |
| MUL_MAT q8_0 / f16 de l'encodeur (18 formes, n = 576 à 2 304) | tuiles par défaut | 944,2 ms | 88 | référence |
| | `m` | 727,7 ms | 114 | ×1,3 |
| | `l` 64x64, 64 accumulateurs | 680,1 ms | 122 | ×1,4 |
| | **`l` 128x64x128 (`GGML_VK_WT_L=128,64,128,32,32,1,4,4,16`, retenu)** | **444,5 ms** | **187** | **×2,1** |
| Matvec des LLM (q4_K, q6_K, q5_0, q8_0, BF16, F16 ; 64 formes, n = 1 à 16) | 8 colonnes (amont) | 192,1 ms | 38 | référence |
| | 12 colonnes | 155,0 ms | 47 | ×1,2 |
| | **16 colonnes (`GGML_VK_MMV_MAX_COLS=16`, retenu)** | **103,5 ms** | **70** | **×1,9** |
| | 16 colonnes + `GGML_VK_DMMV_WG=large` | interrompu (18/64 formes) | — | plus lent sur chaque forme mesurée |

- **Flash attention** : le noyau Mali `f16` 32,32 tient 162-164 GFLOPS sur les trois formes ; le générique
  tombe à 58-60 GFLOPS sur 1 024 et 2 304 patches (×2,8 et ×2,7 : 55,1 → 19,9 ms et 272,3 → 99,3 ms). **Exception : 576 patches**, où le générique reste plus
  rapide (4,3 ms, 238 GFLOPS, contre 6,3 ms) : un seuil de taille pour activer le noyau Mali reste à essayer.
  Les tuiles 32,64 et 64,32 en `f32` ne tiennent pas en shared memory (chemin générique, non comptées).
- **MUL_MAT** : la tuile `l` par défaut (128 x 128, 88 GFLOPS) est la plus lente ; 128x64x128 avec 64
  accumulateurs par thread double le débit, comme prévu par la limite de registres du Valhall.
- **Matvec** : 16 colonnes supprime la falaise n = 9-16 de la phase 0. `large` est plus lent à chaque forme
  (n = 1, q4_K 6144x1536 : 574 µs contre 256 µs) et a provoqué l'incident ci-dessous.

### Incident : redémarrage du téléphone (OOM) et correction

Pendant le dernier `perf` de l'étape `tbo` (`GGML_VK_MMV_MAX_COLS=16 GGML_VK_DMMV_WG=large`), le Pixel a
redémarré (kernel panic « System is deadlocked on memory », 10:18 CET). Diagnostic en lecture seule après
le redémarrage (`CRASH_DIAG.md`) : `test-backend-ops`, lancé par le shell adb, occupait **9,0 Gio de RSS**
avec `oom_score_adj` -1000 (hérité d'`adbd`) ; le noyau, ne pouvant le tuer, a paniqué. Sur ce GPU à mémoire
unifiée, les allocations Vulkan comptent dans le RSS : la mémoire a grossi d'un cas à l'autre (fuite ou
croissance par cas), pas un gros tenseur unique. Pas de faute GPU dans le log noyau, correction passée
(66/66) : rien ne prouve une faute du shader. Ni thermique (33-35 °C), ni batterie (54 %).

**Conséquence** : `tbo_summary.json` ne compte que 18 formes pour `mmv_16_large` (54,7 ms) contre 64 pour les
autres, et `choice.json` l'avait retenu à tort. Sur les 18 formes communes, `mmv_16` fait 38,3 ms contre
54,7 ms. **Correction** : `choice.json` passe à `mmv_16` seul (`GGML_VK_MMV_MAX_COLS=16`, sans `large`),
l'original est gardé dans `choice.orig_mmv16large.json`, `tbo_summary.json` est laissé tel que mesuré. Le bench
relancé (`20261205-094327`) impose `--fa/--mm/--mmv` explicitement. Aucun `test-backend-ops` après le panic.
À faire avant d'autres balayages : limiter la mémoire du processus ou ne pas lancer `perf` à `oom_score_adj`
-1000.

### SmolVLM 512 px + patch 1 passe (`20261205-094327`, Q4_K_M)

`bench` : 5 variantes x 2 tours x 5 images (n = 10), ordre inversé au 2e tour ; puis `val50` sur la variante
la plus rapide. Médianes en ms ; toutes les variantes font 10/10.

| Variante | Total | Encodeur image | Image dans le LLM | Préremplissage texte | Génération |
|---|---|---|---|---|---|
| `mali_base` (nouveau binaire, noyaux coupés, matvec 8 colonnes) | 4 182 | 2 487 | 35 | 314 | 1 110 |
| `fa` (FA Mali `f16` 32,32 + matvec 16) | 3 882 | 2 069 | 37 | 318 | 1 222 |
| `fa_mm` (+ tuile MUL_MAT 128x64x128) | 3 303 | 1 351 | 50 | 511 | 1 107 |
| **`split_fa_mm`** (`fa_mm`, LLM sur le CPU : `-dev none -mmdev Vulkan0`) | **2 291** | **1 324** | 371 | 227 | 198 |
| `cpu` | 2 618 | 1 742 | 231 | 254 | 203 |
| **val50 : `split_fa_mm`, n = 50** | **2 332** (p90 2 426) | 1 324 | 375 | 259 | 191 |

- **val50 : 50/50 exacts** (IC 95 % [92,9 ; 100]), 100 % des cases, 163 tokens/s en génération.
- **L'encodeur passe de 2,49 à 1,32 s (−47 %)** : −0,42 s avec la FA, −0,72 s de plus avec la tuile MUL_MAT.
  Il bat maintenant celui du CPU (1,74 s), d'où le gain de `split` sur le tout-CPU (−0,33 s, −12 %).
- Tout sur le GPU (`fa_mm`), la génération reste à 1,1 s (29 tokens/s contre 163 sur le CPU) : le LLM de
  256M reste mieux sur le CPU.
- **Contrôles** (n = 10, même session) : ancien binaire Vulkan 4 306 et 4 240 ms, nouveau binaire noyaux
  coupés 4 208 ms : les patchs ne changent rien quand les noyaux sont coupés.

### Gemma 4 E2B img70 (`20261205-104016`, Q4_K_M imatrix ple4)

Modèle réentraîné à 64 tokens d'image (`gemma4-e2b-fen-img70_20261205-0259`, voir
[evaluation.md](evaluation.md#1-entraînement-et-test-sur-kaggle) et
[quantization.md](quantization.md#14-gemma-4-e2b-en-gguf-k-quant-avec-imatrix-03122026)), mmproj Q8_0 sans
l'encodeur audio, 86 tokens de prompt. 3 variantes x 2 tours x 5 images (n = 10), médianes en ms, toutes 10/10.

| Variante | Total | Encodeur image | Image dans le LLM | Préremplissage texte | Génération |
|---|---|---|---|---|---|
| `ref` (Vulkan `-ngl 99`, binaire d'origine) | 8 778 | 2 337 | 11 | 1 505 | 4 617 (6,7 tokens/s) |
| `cpu` | 5 250 | 1 562 | 629 | 516 | 2 395 (12,5 tokens/s) |
| **`split_fa_mm`** (encodeur Mali avec nos noyaux, LLM CPU) | **4 924** | **1 361** | 647 | 486 | 2 241 (13,6 tokens/s) |

- **4,9 s par image, contre 20,2 s pour le modèle à 256 tokens** (section 18, Vulkan) : ×4,1.
- `split_fa_mm` bat le CPU de 0,3 s, presque entièrement sur l'encodeur (1,56 → 1,36 s).
- En Vulkan, la génération reste lente (6,7 tokens/s) et le préremplissage de 86 tokens coûte 1,5 s : pour
  Gemma, le LLM doit tourner sur le CPU.

### `tokembd` : tête de sortie en Q6_K / Q4_K (Gemma 0759 ple4, 256 tokens, `20261205-100533`)

| Variante | Taille LLM | Total (ms) | Génération (ms) | Exact (n = 10) | VM val50 |
|---|---|---|---|---|---|
| `ref` (`token_embd` Q8_0) | 2,91 Go | 19 968 | 4 682 | 10/10 | 98 % |
| `tokembd_q6k` | 2,81 Go | 19 796 | 4 577 | 10/10 | 100 % |
| `tokembd_q4k` | 2,71 Go | 19 722 | 4 489 | **8/10** | 98 % |

**Écarté** : −1 % de temps total et −2 à −4 % de génération, dans le bruit ; la tête de sortie ne domine pas la
génération sur le Mali, et Q4_K perd 2 images sur 10. Le gain de taille (0,1-0,2 Go) ne justifie pas le
changement.
