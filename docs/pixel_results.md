# Pixel 8 Pro : résultats sur le téléphone

Métriques (exact, cases, FEN valides), intervalles de confiance et précautions de lecture : en tête de [evaluation.md](evaluation.md). Les sections gardent leur numéro d'origine ; l'index est dans [results/README.md](../results/README.md). **Chaque section utilise ses propres runs. Ne pas combiner les chiffres de sections différentes.**

## 12. Pixel 8 Pro : SmolVLM 1024 px sur le CPU du téléphone (03/12/2026)

Bundle `outputs/pixel_bundle` (les 50 images de val des sections [3](quantization.md#3-gguf-avec-llamacpp) et [10](quantization.md#10-réévaluation-gguf-avec-le-prétraitement-aligné-02122026), GGUF Q4_K_M et Q8_0, mmproj
Q8_0 à 1024 px). llama.cpp au même commit que la VM (`5f83714`), compilé avec le NDK r27c pour arm64
(`armv8.2-a+dotprod+i8mm+fp16`), CPU seulement. Le téléphone n'a pas Termux/Python utilisable : le serveur
est lancé sur le téléphone par `adb shell` (`/data/local/tmp/i2f`) et les requêtes partent du PC Windows par
`adb forward` (pilote `phone_bench_adb.py`, même format de sortie que `phone_bench.py`). Mode serveur,
4 threads, 1 requête de chauffe exclue. Comparaison avec `scripts/pixel/compare_phone_vm.py`, résultats
dans `outputs/pixel_bundle/results/phone/` (hors git).

| Run | Exact [IC 95 %] | Latence médiane (p90) | Prompt + image | Génération | Démarrage |
|---|---|---|---|---|---|
| VM, Q4_K_M, 2 threads | 49/50 [89,5 ; 99,6] | 9,8 s (9,9 s) | 9,3 s | 86 tokens/s | 0,4 s |
| **Pixel 8 Pro, Q4_K_M, 4 threads** | 49/50 [89,5 ; 99,6] | **35,0 s (43,6 s)** | 34,0 s | 59 tokens/s | 0,7 s |
| VM, Q8_0, 2 threads | 49/50 [89,5 ; 99,6] | 9,8 s (9,9 s) | 9,3 s | 87 tokens/s | 0,6 s |
| **Pixel 8 Pro, Q8_0, 4 threads** | 49/50 [89,5 ; 99,6] | **34,2 s (42,5 s)** | 32,8 s | 72 tokens/s | 1,4 s |

- **Même sortie que la VM sur les 50 images**, pour les deux quantisations (McNemar p = 1).
- **Le temps est presque entièrement dans l'encodage de l'image** (5 passes de SigLIP par image, voir
  [section 13](quantization.md#13-smolvlm-à-512-px-sans-découpage-03122026)) ; la génération prend environ 0,5 s.
- **Conditions défavorables, non représentatives d'un usage optimal** : téléphone branché sur l'USB du PC
  (batterie « not charging », 46 → 43 %), fréquences plafonnées (cœurs big 1,6 à 2,1 GHz pour 2,9 GHz au
  maximum, mid 1,3 à 1,6 GHz pour 2,4), peau 39 → 41 °C, RAM presque pleine. Écran maintenu allumé.
- GPU et modèle 512 px : voir [section 15](#15-pixel-8-pro--smolvlm-512-px-avec-le-patch-1-passe-cpu-et-gpu-vulkan-03122026).

## 15. Pixel 8 Pro : SmolVLM 512 px avec le patch 1 passe, CPU et GPU Vulkan (03/12/2026)

Modèle : SmolVLM 512 px de la [section 13](quantization.md#13-smolvlm-à-512-px-sans-découpage-03122026), **Q4_K_M**, mmproj Q8_0, bundle `outputs/pixel_bundle_512` (les
mêmes 50 images de val). Binaires Android compilés depuis `~/llama.cpp-onepass` (commit `5f83714` + patch
de la [section 13](quantization.md#13-smolvlm-à-512-px-sans-découpage-03122026)), CPU seul (`llama-server-onepass`) ou backend Vulkan (`llama-server-vulkan-onepass`, CPU en
repli). Même protocole que la [section 12](#12-pixel-8-pro--smolvlm-1024-px-sur-le-cpu-du-téléphone-03122026) : serveur lancé par `adb shell`, requêtes depuis le PC Windows par
`adb forward`, mode serveur, 4 threads, 1 requête de chauffe exclue, décodage glouton. Résultats bruts
(`predictions.jsonl`, `run_info.json`) dans `outputs/pixel_bundle_512/results/phone/` (hors git).

| Run (Pixel 8 Pro) | Exact | Latence médiane (p90) | Prompt + image | Génération | Débit génération |
|---|---|---|---|---|---|
| 1024 px, CPU ([section 12](#12-pixel-8-pro--smolvlm-1024-px-sur-le-cpu-du-téléphone-03122026), rappel) | 49/50 | 35,0 s (43,6 s) | 34,0 s (352 tokens) | 0,53 s | 59 tokens/s |
| **512 px + patch, CPU** | **50/50** [92,9 ; 100] | **6,5 s** (13,7 s) | 6,0 s (86 tokens) | 0,32 s | 104 tokens/s |
| **512 px + patch, Vulkan `-ngl 99`** (Mali-G715) | **50/50** [92,9 ; 100] | **4,3 s** (4,6 s) | 2,9 s (86 tokens) | 1,17 s | 26 tokens/s |
| 512 px + patch, Vulkan, essai de 3 images | 3/3 | 4,5 s | 2,9 s | 1,25 s | 24 tokens/s |
| Hybride : encodeur Vulkan, LLM CPU (`-ngl 0`) | 8/9 (arrêté) | 55 s | 23 s | 39 s | 0,8 tokens/s |
| Hybride `-ngl 0 --no-host`, 3 images | 3/3 | 7,6 s | 5,7 s | 1,0 s | 35 tokens/s |
| Hybride `-ngl 0 --no-host --no-op-offload`, 3 images | 3/3 | 10,4 s | 9,0 s | 1,3 s | 24 tokens/s |

- **512 px + patch : 35 s → 4,3 s par image sur le téléphone (environ 8 fois plus rapide), 50/50 exacts**
  sur CPU comme sur GPU. Les deux runs donnent exactement les mêmes 50 FEN que la VM avec le patch ([section 13](quantization.md#13-smolvlm-à-512-px-sans-découpage-03122026), Q4_K_M, run `20261203-130817`).
- **Le GPU est bien utilisé** : avec `-lv 4` (`llama-mtmd-cli-vulkan-onepass` sur une image), le Mali-G715
  est détecté, les 31 couches sur 31 du LLM et l'encodeur d'image (`mtmd_backends: using Vulkan0 backend`)
  sont sur Vulkan0, environ 390 Mo de mémoire GPU.
- **Le GPU encode l'image 2 fois plus vite que le CPU (2,9 s contre 6,0 s) mais génère 4 fois moins vite**
  (26 contre 104 tokens/s). Il reste le plus rapide au total, et surtout le plus **stable** : 3,9 à 4,7 s par
  image, contre 2,7 à 18,6 s sur le CPU (des générations du CPU tombent à 3 tokens/s, probablement
  l'ordonnancement entre cœurs et le bridage des fréquences).
- **Le mode hybride (encodeur sur le GPU, LLM sur le CPU) ne marche pas avec cette build.** Avec `-ngl 0`
  seul, les poids du LLM sont dans un tampon hôte Vulkan et le CPU les lit très lentement : 0,8 token/s,
  55 s par image ; le run a été arrêté à 9 images (une erreur sur l'image 4, une pièce de mauvaise couleur).
  Avec `--no-host`, 7,6 s ; avec en plus `--no-op-offload`, 10,4 s : toujours plus lent que tout sur le GPU.
  Ces essais de 3 images ont été faits en fin de séance, téléphone déjà chaud.
- **Conditions** (mêmes réserves qu'en [section 12](#12-pixel-8-pro--smolvlm-1024-px-sur-le-cpu-du-téléphone-03122026)) : téléphone branché sur l'USB du PC (« not charging »),
  batterie 48 → 46 %, température batterie 36,5 → 39,1 °C, statut thermique Android 0 → 1 à la fin de
  chaque run de 50 images. Températures CPU (HAL) 45-47 °C au début, 53-57 °C à la fin ; peau virtuelle
  37 → 39-40 °C. Fréquences maximales autorisées à la fin du run CPU : big 1,9 GHz (au lieu de 2,9),
  mid 1,4 GHz (au lieu de 2,4) ; à la fin du run Vulkan : big 1,2 GHz, mid 1,1 GHz. Écran maintenu allumé
  par un appui virtuel sur la touche « réveil » toutes les 20 s (réglage « Rester activé » non modifié).
- **Run écarté** (`20261203-181427_INVALID_vulkan_try3_answered_by_cpu_server`) : le premier essai Vulkan a
  été servi par le serveur CPU du run précédent, resté en vie. Le pilote ne le reconnaissait pas, car son
  nom de processus était `llama-server-onepass` et non `./llama-server...`. Le serveur Vulkan n'a pas pu
  ouvrir le port (`couldn't bind`) et `/health` a répondu à sa place. Corrigé dans `phone_bench_adb.py` :
  arrêt de tout processus `llama-server*`, run refusé si un serveur tourne encore ou si le port est déjà
  pris. Les runs de la [section 12](#12-pixel-8-pro--smolvlm-1024-px-sur-le-cpu-du-téléphone-03122026) et le run CPU ci-dessus ont été vérifiés (pas de `couldn't bind`).
- Pas encore mesuré : téléphone sur secteur ou sur batterie seule (hors USB du PC), autres nombres de threads,
  Gemma 4 E2B sur le téléphone.

## 18. Pixel 8 Pro : Gemma 4 E2B Q4_K_M imatrix ple4, CPU et GPU Vulkan (05/12/2026)

Modèle : Gemma 4 E2B run 0759, **Q4_K_M imatrix ple4** (3,47 Go avec le mmproj Q8_0, voir
[section 14](quantization.md#14-gemma-4-e2b-en-gguf-k-quant-avec-imatrix-03122026)), 256 tokens d'image
(`--image-min-tokens 256 --image-max-tokens 256`, comme à l'entraînement), template sans réflexion. Bundle
`outputs/pixel_bundle_gemma_ple4` (`scripts/pixel/make_pixel_bundle_gemma.py`, les 50 images de val des
sections précédentes), mêmes binaires Android qu'en [section 15](#15-pixel-8-pro--smolvlm-512-px-avec-le-patch-1-passe-cpu-et-gpu-vulkan-03122026)
(`5f83714` + patch 1 passe, sans effet sur Gemma). Même protocole : serveur par `adb shell`, 4 threads,
1 requête de chauffe exclue, décodage glouton, `-lv 4` pour lire les temps de chaque étape dans le log du
serveur. Résultats bruts dans `outputs/pixel_bundle_gemma_ple4/results/phone/` (hors git).

| Run (Pixel 8 Pro) | Exact [IC 95 %] | Latence médiane (p90) | Encodeur image | Image dans le LLM | Préremplissage texte | Génération |
|---|---|---|---|---|---|---|
| VM, CPU 4 threads (rappel, `llama-mtmd-cli`) | 49/50 [89,5 ; 99,6] | 10,5 s | | | | |
| **Vulkan `-ngl 99`** (Mali-G715) | 49/50 [89,5 ; 99,6] | **20,2 s** (21,4 s) | **11,05 s** (55 %) | 1,91 s | 2,06 s | 4,77 s (6,3 tokens/s) |
| CPU | 49/50 [89,5 ; 99,6] | 26,8 s (36,7 s) | 14,0 s | 4,24 s | 4,53 s | 3,81 s (8,1 tokens/s) |
| **img70** (64 tokens d'image), encodeur Mali avec nos noyaux + LLM CPU, n = 10 | 10/10 [72,2 ; 100] | **4,9 s** | 1,36 s | 0,65 s | 0,49 s | 2,24 s (13,6 tokens/s) |

*Médianes sur les 50 images. « Image dans le LLM » = passage des 256 tokens d'image dans le modèle de
langue (`image decoded`) ; « préremplissage texte » = le reste du prompt (278 tokens au total, donc environ
22 tokens de texte). Génération : 31,5 tokens en médiane.*

- **Même précision que la VM** : 49/50 sur le GPU comme sur le CPU. Le run Vulkan se trompe sur la même
  image que la VM (n° 49, un cavalier lu comme une dame) ; le run CPU réussit celle-ci mais décale une pièce
  sur l'image 17 (99,84 % des cases).
- **L'encodeur d'image prend plus de la moitié du temps** (11 s sur 20 s en Vulkan) : c'est la cible
  principale. Réduire le budget d'image (256 → 140 ou 70 tokens) est la piste testée ensuite.
- **Anomalie : environ 22 tokens de texte coûtent 2 s en Vulkan**, autant que les 256 tokens d'image
  (1,9 s). À analyser dans le log du serveur.
- **Le GPU reste plus rapide et plus stable que le CPU** (p90 21,4 s contre 36,7 s), mais génère moins vite
  (6,3 contre 8,1 tokens/s), comme pour SmolVLM.
- **Conditions** : téléphone branché sur l'USB du PC (500 mA), batterie 19 → 15 % (Vulkan) puis 17 → 14 %
  (CPU), en charge au départ. Vulkan : batterie 33,5 → 41,3 °C, statut thermique Android 0 → 2. CPU :
  34,0 → 38,5 °C, statut 0 → 1, latences très dispersées (p90 36,7 s), signe de bridage des fréquences.
- **Suite (05/12) : img70.** Le modèle réentraîné à 64 tokens d'image (97,7 % sur le test HF, 96 % sur val50
  en GGUF) passe à 4,9 s par image sur le téléphone, avec les noyaux Mali de
  [pixel_kernels.md](pixel_kernels.md#19-résultats-sur-le-pixel-8-pro-05122026) (5,3 s en tout-CPU, 8,8 s en
  tout-Vulkan). Mesuré sur 10 images seulement, pas encore sur les 50.
- Essais de 3 images avant chaque run (`20261205-012836`, `20261205-013027`) : 3/3 exacts, 20,1 s en Vulkan,
  17,3 s en CPU. Non comptés.
