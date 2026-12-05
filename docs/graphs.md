# Graphes et constats

Métriques (exact, cases, FEN valides), intervalles de confiance et précautions de lecture : en tête de [evaluation.md](evaluation.md). Les sections gardent leur numéro d'origine ; l'index est dans [results/README.md](../results/README.md). **Chaque section utilise ses propres runs. Ne pas combiner les chiffres de sections différentes.**

## 16. Graphes : apprentissage, checkpoints, quantification, erreurs (03/12/2026)

`scripts/plot_intermediate.py` (CPU, quelques secondes) produit quatre graphes dans `results/plots/`, à
partir des seuls fichiers légers des runs (`trainer_state.json`, prédictions, logs d'évaluation), sans les
poids. Les chiffres sont repris dans `results/plots/intermediate_summary.json`.

| Graphe | Contenu |
|---|---|
| `a_loss_curves.png` | loss d'entraînement (moyenne glissante) et d'évaluation de tous les runs |
| `b_accuracy_by_checkpoint.png` | exact match par checkpoint (SmolVLM avec early stopping, Gemma), sur paulprt |
| `c_quant_tradeoff.png` | exact match, taille et latence par quantification, VM et Pixel 8 Pro, val50 |
| `d_confusion_gemma0759.png` | confusions par case de Gemma 0759 : GGUF Q4_K_M imatrix (val50), HF (test Kaggle, n = 1 000) |

- **Apprentissage** : les runs Kaggle 10k finissent entre 1 et 4·10⁻³ de loss en 625 pas, sauf
  `gemma4-e2b-qat-fen-hf_20261121-0053` (environ 3·10⁻²). La loss d'évaluation suit la loss d'entraînement
  (pas de sur-apprentissage sur 1 epoch). Le full fine-tune de SmolVLM descend plus bas que les LoRA (eval
  8,4·10⁻⁴ contre environ 2·10⁻³).
- **Checkpoints (paulprt)** : SmolVLM passe de 16 % à 99,5 % sur val (n = 200) entre 300 et 2 700 pas, mais
  aucun checkpoint ne dépasse 27 % sur les 15 vraies photos (Gemma : 7 à 13 %). La précision sur val ne
  prédit pas le passage aux vraies photos.
- **Quantification** : les K-quants avec imatrix de Gemma 0759 restent entre 96 et 100 %, contre 62 % (0 % pour
  QAT) en Q4_0 sans imatrix. Le Q4_K_M « ple4 » (3,47 Go avec mmproj) est le plus petit sans perte mesurée.
- **Erreurs (Gemma 0759)** : en GGUF Q4_K_M, 1 case fausse sur 3 200 sur val50 (une dame lue comme cavalier).
  En HF sur le test Kaggle, 37 cases fausses sur 63 936 : 21 pièces oubliées ou ajoutées, 11 erreurs de
  couleur, 5 erreurs de type de pièce.

### Les quatre graphes

#### Courbes de loss de tous les runs

![Courbes de loss de tous les runs](../results/plots/a_loss_curves.png)

*Loss d'entraînement (trait plein, lissée) et de validation (pointillés) des 13 runs, Gemma 4 E2B et SmolVLM-256M, sur Kaggle 10k et paulprt. Les runs Kaggle finissent entre 1 et 4·10⁻³ en 625 pas, sauf `gemma4-e2b-qat-fen-hf_20261121-0053`, qui plafonne vers 3·10⁻² (eval 2,7·10⁻²).*

#### Précision par checkpoint (paulprt)

![Précision par checkpoint (paulprt)](../results/plots/b_accuracy_by_checkpoint.png)

*Exact match de chaque checkpoint sauvegardé : SmolVLM (run avec early stopping, 9 checkpoints) et Gemma paulprt. SmolVLM passe de 16 % à 99,5 % sur val (n = 200) entre 300 et 2 700 pas, mais ne dépasse jamais 27 % sur les 15 plateaux Lichess/Chess.com. Gemma reste entre 7 et 13 %.*

#### Quantification : précision, taille, latence

![Quantification : précision, taille, latence](../results/plots/c_quant_tradeoff.png)

*Les 50 mêmes images de val. En haut, la VM (CPU, 4 threads, modèle rechargé à chaque image ; hachuré = ancienne mesure à 2 threads). En bas, le Pixel 8 Pro (médiane, moustache au p90). Gemma 0759 : bf16 100 %, quants imatrix entre 96 et 100 % (ple4 : 98 % pour 3,47 Go). Gemma img70 (64 tokens d'image) : 96 % pour 3,14 Go, 6,0 s. SmolVLM 512 px avec le patch 1 passe : 100 % en 1,7 s ; sur le Pixel, 2,3 s par image avec l'encodeur sur le Mali (nos noyaux) et le LLM sur le CPU (50/50), 4,3 s tout sur le GPU, contre 35 s pour le modèle 1024 px. Gemma img70 sur le Pixel (4,9 s, n = 10) n'y figure pas : le graphe ne garde que les runs de 50 images.*

#### Erreurs case par case de Gemma 0759

![Erreurs case par case de Gemma 0759](../results/plots/d_confusion_gemma0759.png)

*Matrice de confusion par case. À gauche, le GGUF Q4_K_M imatrix sur val50 ; à droite, le modèle HF (LoRA) sur le test Kaggle (1 000 positions). GGUF Q4_K_M : 1 case fausse sur 3 200 (une dame blanche lue comme cavalier). HF : 37 sur 63 936, dont 21 pièces oubliées ou ajoutées, 11 erreurs de couleur et 5 erreurs de type de pièce.*

### Mesure homogène à 4 threads

`scripts/eval_quants_4threads.sh` réévalue sur val50 tous les GGUF de Gemma 0759 (bf16 compris) et de
SmolVLM dans les mêmes conditions : CPU de la VM, 4 threads, `scripts/eval_gguf.py` (`llama-mtmd-cli`, qui
recharge le modèle à chaque image). Seuls les Q4_0 et Q8_0 des runs Gemma 1447 et 1742 restent mesurés à
2 threads (hachurés dans le graphe c).

| Modèle | GGUF | Taille avec mmproj | Exact | Cases | s/image |
|---|---|---|---|---|---|
| Gemma 4 E2B 0759 | bf16 | 9,83 Go | **100 %** | 100 % | 12,0 |
| Gemma 4 E2B 0759 | Q6_K imatrix | 5,05 Go | 100 % | 100 % | 10,2 |
| Gemma 4 E2B 0759 | Q5_K_M imatrix | 4,84 Go | 96 % | 99,91 % | 10,1 |
| Gemma 4 E2B 0759 | Q4_K_M imatrix | 4,64 Go | 98 % | 99,97 % | 10,6 |
| Gemma 4 E2B 0759 | Q4_K_M imatrix ple4 | 3,47 Go | 98 % | 99,97 % | 10,5 |
| Gemma 4 E2B img70 (64 tokens d'image) | Q4_K_M imatrix ple4, mmproj sans audio | 3,14 Go | 96 % | 97,97 % | 6,0 |
| SmolVLM 1024 px | Q4_K_M | 0,23 Go | 96 % | 97,97 % | 18,2 |
| SmolVLM 1024 px | Q8_0 | 0,28 Go | 94 % | 94,0 % | 18,1 |
| SmolVLM 512 px | Q4_K_M | 0,23 Go | 98 % | 99,97 % | 2,7 |
| SmolVLM 512 px | Q8_0 | 0,28 Go | 98 % | 99,97 % | 2,7 |
| SmolVLM 512 px, patch 1 passe | Q4_K_M | 0,23 Go | **100 %** | 100 % | **1,7** |
| SmolVLM 512 px, patch 1 passe | Q8_0 | 0,28 Go | **100 %** | 100 % | **1,7** |

- Le bf16 fait 100 % : les quants imatrix perdent au plus 1 ou 2 images sur 50, écart non significatif à
  n = 50.
- La quantification change peu la latence de Gemma (10 à 12 s) : le temps est dominé par le chargement du
  modèle et l'encodeur d'image.
- SmolVLM 1024 px a 1 et 2 réponses tronquées (Q4_K_M, Q8_0), qui expliquent une partie des 94-96 %.

## 17. Constats

- **SmolVLM à 512 px sans découpage divise par 3,5 le temps d'entraînement à précision égale** : environ
  11 min pour 625 pas contre 36 à 40 min à 1024 px, pour 99,4 % d'exact match dans les deux cas (val n = 500).
  Les plateaux font 400 × 400 px : la résolution d'entrée doit suivre celle des données, et se tester tôt. Sur
  les cinq runs SmolVLM à 1024 px, cela représente environ 3 h de GPU (`results/training_times.json`).
- **Un patch de 16 lignes dans llama.cpp aligne l'inférence sur l'entraînement**
  (`patches/llama.cpp-5f83714-idefics3-onepass.patch`). Quand l'image tient dans une tuile, llama.cpp
  l'encodait deux fois (tuile + vue d'ensemble). Avec le patch : 1 passage d'encodeur au lieu de 2, prompt de
  86 tokens au lieu de 153, **1,7 s au lieu de 2,7 s par image sur la VM, et 4,3 s sur le GPU du Pixel 8 Pro**
  (6,5 s sur son CPU), contre 35 s pour le modèle 1024 px.
- **Gemma 4 E2B concentre l'essentiel du temps GPU** : environ 1 h 40 par run de 625 pas (0759), jusqu'à
  près de 12 h pour paulprt, contre 11 à 60 min pour SmolVLM. Son image coûte 256 tokens quelle que soit la
  résolution. **Piste suivante : réduire ce budget (70 ou 140 tokens)**, ce qui accélérerait entraînement et
  inférence, notamment sur téléphone où l'encodeur domine. Non testé.
- **Choix pour le téléphone** : SmolVLM 512 px + patch, Q4_K_M (0,23 Go), sur GPU Vulkan : 100 % sur val50,
  4,3 s par image, latence stable. Pour Gemma, le Q4_K_M imatrix ple4 (3,47 Go) : 98 % et 20,2 s par image
  sur le GPU du téléphone, dont 11 s d'encodeur ([section 18](pixel_results.md#18-pixel-8-pro--gemma-4-e2b-q4_k_m-imatrix-ple4-cpu-et-gpu-vulkan-05122026)).
- **Mise à jour (05/12/2026)** : avec nos noyaux Vulkan pour le Mali (encodeur sur le GPU, LLM sur le CPU),
  SmolVLM passe à 2,29 s par image (50/50 sur val50) ; Gemma réentraîné à 64 tokens d'image (img70) garde
  97,7 % sur le test et passe à 4,9 s ([pixel_kernels.md](pixel_kernels.md#19-résultats-sur-le-pixel-8-pro-05122026)).
