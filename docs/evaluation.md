# Entraînement et évaluation : résultats détaillés


Matériel : Quadro RTX 5000 (16 Go) pour l'entraînement et l'évaluation HF/PEFT ; CPU de la même VM
(2 ou 4 threads) pour les GGUF ; Pixel 8 Pro dans [pixel_results.md](pixel_results.md).

Métriques (`src/image2fen/fen.py`) :

- **exact** : les 64 cases sont justes ;
- **cases** : part des 64 cases justes, comptée **0 si le FEN est invalide** ;
- **valide** : le FEN se lit comme 8 rangées de 8 cases.

**Entre crochets : intervalles de confiance (IC) à 95 %, en %.** Wilson pour « exact » ; bootstrap sur
les images (2 000 tirages, graine 0) pour « cases ». Pas d'IC pour les cases quand toutes les images ont
le même score : le bootstrap ne dit alors rien. Les IC mesurent seulement l'incertitude due au nombre
d'images, pas la variation entre plusieurs entraînements (un seul run par ligne). Sur les mêmes images,
des IC qui se chevauchent ne prouvent pas l'absence de différence : il faudrait un test apparié. Pour
les refaire depuis les prédictions (hors git) : `python scripts/published_ci.py`. Détails (précision et
rappel sur les cases occupées, matrices de confusion) dans `results/published_ci.json`.

Les pourcentages ont été recalculés le 01/12/2026 à partir des prédictions image par image. Ces
prédictions et les logs (`logs/`, `outputs/`) sont hors git. Le dépôt ne contient que
`results/runs/*/` (historique de loss et métriques de validation, modèles entraînés sur Kaggle),
`results/run_metrics.json` (scores train et test Kaggle, temps et VRAM, extraits des logs),
`results/gguf_val50.json` et les graphes. Les scores hors distribution et de quantisation simulée ne
sont pas dans ces fichiers, et aucun score ne peut être recalculé sans les prédictions. Les poids n'y sont pas non plus.

**Chaque section utilise ses propres runs. Ne pas combiner les chiffres de sections différentes.**

Les sections gardent leur numéro d'origine ; l'index est dans [results/README.md](../results/README.md).

## 1. Entraînement et test sur Kaggle

Données : `koryakinp/chess-positions`, 10 000 images d'entraînement, 1 epoch (625 steps), Unsloth.
Modèles évalués **avant toute conversion GGUF** (HF/PEFT).

Runs : `smolvlm-256m-fen_20261109-0943` (LoRA 16-bit) et `gemma4-e2b-fen_20261109-0759` (QLoRA 4-bit,
Gemma d'origine, pas la version QAT).

| Modèle | Split | n | Exact | Cases | FEN valides |
|---|---|---|---|---|---|
| SmolVLM-256M | val, avant fine-tuning | 100 | 0 % [0 ; 3,7] | 0 % | 0 % |
| SmolVLM-256M | train (images vues) | 200 | 100 % [98,1 ; 100] | 100 % | 100 % |
| SmolVLM-256M | val | 500 | 99,4 % [98,3 ; 99,8] | 99,60 % [98,99 ; 100] | 99,6 % |
| SmolVLM-256M | **test** | 1 000 | **99,8 %** [99,3 ; 99,9] | 99,80 % [99,5 ; 100] | 99,8 % |
| Gemma 4 E2B | val, avant fine-tuning | 100 | 0 % [0 ; 3,7] | 8,5 % [5,19 ; 12,05] | 19 % |
| Gemma 4 E2B | train (images vues) | 200 | 98,5 % [95,7 ; 99,5] | 99,97 % [99,93 ; 100] | 100 % |
| Gemma 4 E2B | val | 500 | 97,8 % [96,1 ; 98,8] | 99,96 % [99,92 ; 99,98] | 100 % |
| Gemma 4 E2B | **test** | 1 000 | **97,7 %** [96,6 ; 98,5] | 99,84 % [99,62 ; 99,96] | 99,9 % |
| Gemma 4 E2B img70 (64 tokens d'image) | val | 500 | 98,8 % [97,4 ; 99,4] | 99,54 % | 99,6 % |
| Gemma 4 E2B img70 (64 tokens d'image) | **test** | 1 000 | **97,7 %** [96,6 ; 98,5] | 99,84 % | 99,9 % |

- **img70** (05/12/2026) : `gemma4-e2b-fen-img70_20261205-0259`, mêmes réglages que 0759
  (`configs/gemma4_e2b_img70.yaml`) mais `max_soft_tokens: 70`, soit **64 tokens d'image au lieu de 256**.
  Même précision sur le test : 977/1 000 dans les deux cas, avec 36 prédictions différentes sur 1 000 (le score
  identique est une coïncidence). Entraînement 1 h 24 (contre 1 h 42), 4,0 s par image en évaluation HF. Le modèle 0759 utilisé
  tel quel avec 64 tokens tombe à 6 % sur val50 : il faut réentraîner.
- Les scores « avant fine-tuning » viennent de deux runs séparés du modèle de base :
  `smolvlm-256m-fen_20261109-1045` et `gemma4-e2b-fen_20261109-0743`.
- Temps d'entraînement : SmolVLM 40 min, Gemma 1 h 42. L'entraînement de SmolVLM a tourné pendant la
  validation de Gemma sur le même GPU : ses 40 min sont sans doute un peu surestimées.
- Le **99,8 %** vaut pour le modèle **non converti** (HF/PEFT) et **uniquement sur Kaggle** : les
  versions GGUF sont évaluées à part ([section 3](quantization.md#3-gguf-avec-llamacpp)), les autres styles de plateau aussi ([section 5](#5-hors-distribution)).
- Pas de surapprentissage visible : moins de 1 point d'écart entre train et test.
- Pas de fuite : aucun chemin d'image ni FEN commun entre train (78 000 images, donc aussi les 10 000
  utilisées), val (2 000) et test (20 000).

![Métriques finales](../results/plots/metrics_10k_kaggle.png)

*Runs du 09/11/2026 (ceux du tableau) : train n = 200, val n = 500, test n = 1 000.*

![Loss train/eval](../results/plots/loss_train_eval_10k_kaggle.png)

*Autres runs : relances du 20/11/2026 avec une loss de validation toutes les 25 steps (200 images),
`smolvlm-256m-fen_20261120-1351` et `gemma4-e2b-fen_20261120-1447`. Elles obtiennent 99,2 % et 97,2 %
exact en val (n = 500).*

## 2. Unsloth contre Hugging Face

Données : mêmes 10 000 images Kaggle. Split : **val, n = 500**, modèles non convertis. Gemma est ici la
version **QAT**, pas celle de la [section 1](#1-entraînement-et-test-sur-kaggle). Le temps inclut une loss de validation (200 images) toutes
les 25 steps. Un run par ligne.

| Modèle | Méthode | Run | Temps | VRAM max | Exact (val) | Cases (val) |
|---|---|---|---|---|---|---|
| SmolVLM-256M | Unsloth LoRA 16-bit | `smolvlm-256m-fen_20261120-1351` | 36 min | 2,6 Go * | 99,2 % [98 ; 99,7] | 99,79 % [99,38 ; 100] |
| SmolVLM-256M | HF LoRA 16-bit | `smolvlm-256m-fen-hf_20261120-2235` | 61 min | 4,4 Go | 99,2 % [98 ; 99,7] | 99,59 % [98,99 ; 100] |
| SmolVLM-256M | HF fine-tuning complet | `smolvlm-256m-fen-hf-full_20261120-2146` | 39 min | 6,3 Go | 100 % † [99,2 ; 100] | 100 % |
| Gemma 4 E2B QAT | Unsloth QLoRA 4-bit | `gemma4-e2b-qat-fen_20261120-1742` | 130 min | 8,2 Go * | 97,6 % [95,9 ; 98,6] | 99,15 % [98,34 ; 99,77] |
| Gemma 4 E2B QAT | HF QLoRA 4-bit | `gemma4-e2b-qat-fen-hf_20261121-0053` | 220 min | 13,1 Go | 65,2 % ‡ [60,9 ; 69,2] | 98,28 % [97,51 ; 98,9] |
| Gemma 4 E2B QAT | HF non quantisé, vision + 6 couches | `gemma4-e2b-qat-fen-hf6_20261121-0714` | 320 min § | 14,7 Go | 98,4 % [96,9 ; 99,2] | 99,57 % [98,96 ; 99,98] |

- \* VRAM Unsloth mesurée après coup sur des runs séparés de **30 steps sans évaluation** : pas
  strictement comparable aux runs HF complets.
- † Le 100 % du fine-tuning complet est un score de **validation** (n = 500). Ce modèle n'a pas été
  évalué sur le test. Son learning rate est différent : 3e-5, contre 3e-4 pour les deux LoRA.
- ‡ Cause non cherchée.
- § Entraînement de la vision et des 6 dernières couches de texte seulement : le modèle entier ne tient
  pas sur la carte. Learning rate 3e-5 (d'après le log), contre 2e-4 pour les QLoRA. Le run a planté à
  la sauvegarde finale (disque plein) et a été repris au step 500 : le score vient de la reprise, le
  temps vient du premier passage.
- Une évaluation GGUF tournait sur le CPU pendant l'essentiel du run Unsloth SmolVLM (36 min). Le run
  HF LoRA du tableau est une relance faite pour éviter ce type de chevauchement. Le premier essai
  (`smolvlm-256m-fen-hf_20261120-2029`, en partie en même temps qu'un export GGUF) avait donné 61 min
  et 99,4 %.

**Conclusion :** sur SmolVLM, Unsloth est **environ 40 % plus rapide à précision égale** (36 min contre
61 min en LoRA). Ces runs ne montrent pas qu'Unsloth est plus précis : il n'y a qu'un run par
méthode, et l'échec de HF QLoRA sur Gemma n'est pas expliqué.

![Unsloth vs HF](../results/plots/unsloth_vs_hf_10k_kaggle.png)

*Mêmes runs que le tableau. L'axe du temps est estimé au prorata des steps.*

## 5. Hors distribution

Chaque modèle maîtrise le style sur lequel il a été entraîné et s'effondre ailleurs. Modèles non
convertis. Les modèles entraînés sur Kaggle sont ceux de la [section 1](#1-entraînement-et-test-sur-kaggle).

Les modèles entraînés sur paulprt (`paulprt/chess-board-to-fen`, 56 144 images) sont :

- SmolVLM, `smolvlm-256m-fen-paulprt_20261109-1426` : arrêté au checkpoint 2700 sur 3 509 steps, choisi
  sur 200 images de val paulprt ;
- Gemma, `gemma4-e2b-fen-paulprt_20261109-1425` : epoch complète.

| Entraîné sur | Évalué sur | n | SmolVLM exact | SmolVLM cases | Gemma exact | Gemma cases |
|---|---|---|---|---|---|---|
| Kaggle | paulprt (test) | 100 | 0 % [0 ; 3,7] | 3,2 % [0,94 ; 6,08] | 6 % [2,8 ; 12,5] | 46,1 % [39,55 ; 52,44] |
| Kaggle | plateaux Lichess/Chess.com | 15 | 5/15 [15,2 ; 58,3] | 33 % [13,33 ; 60] | 4/15 [10,9 ; 52] | 77 % [57,4 ; 96,15] |
| paulprt | paulprt (test) | 500 | 99,6 % [98,6 ; 99,9] | 99,98 % [99,96 ; 100] | 100 % [99,2 ; 100] | 100 % |
| paulprt | Kaggle (test) | 500 | 0 % [0 ; 0,8] | 4,0 % [2,68 ; 5,59] | 0 % [0 ; 0,8] | 70,6 % [68,92 ; 72,28] |
| paulprt | plateaux Lichess/Chess.com | 15 | 1/15 [1,2 ; 29,8] | 12 % [0 ; 29,58] | 2/15 [3,7 ; 37,9] | 76 % [58,44 ; 89,79] |

- Les 15 « plateaux réels » ne sont **ni des photos ni des captures d'écran d'utilisateurs** : ce sont
  des images générées par les services d'images de Lichess (8) et de Chess.com (7), avec des thèmes
  variés et un FEN connu. Aucune photo d'échiquier n'a été testée. À n = 15, une image vaut
  6,7 points.
- Les cases suivent la métrique stricte (0 si le FEN est invalide). Pour SmolVLM entraîné sur Kaggle,
  seuls 5 FEN sur 15 sont valides, et les 5 sont exacts : d'où 33 % dans les deux colonnes.
- Pas de FEN commun entre les 500 images de test paulprt et les 56 144 images d'entraînement. Le test
  paulprt complet (2 000 images) en partage un avec l'entraînement, la val (1 000) deux. Val et test
  paulprt viennent du fichier de test officiel.

## 7. Validateur de FEN et abstention

`src/image2fen/validate.py` rejette les plateaux impossibles aux échecs. Il vérifie : 8 rangées de
8 cases, exactement un roi par camp, aucun pion sur les rangées 1 et 8, au plus 16 pièces et 8 pions par
camp, et des promotions possibles (avec la couleur de case des fous). Il n'utilise pas `python-chess` et
ne voit que la position, pas le trait. L'application peut **s'abstenir** quand un plateau est rejeté.

Mesure faite sur les prédictions enregistrées des 35 scores publiés (`configs/published.yaml`), sans
relancer de modèle : `python scripts/measure_validator.py`, détail complet dans
`results/validator.json`. Couverture = part des réponses acceptées. Précision = part d'exact parmi les
réponses acceptées, à comparer au score exact sans abstention.

| Modèle et jeu | n | Erreurs | Erreurs rejetées (dont FEN mal formés) | Bonnes réponses rejetées | Couverture | Exact sans → précision avec abstention |
|---|---|---|---|---|---|---|
| SmolVLM, test Kaggle | 1 000 | 2 | 2 (2) | 0 | 99,8 % | 99,8 % → 100,0 % |
| Gemma, test Kaggle | 1 000 | 23 | 6 (1) | 0 | 99,4 % | 97,7 % → 98,3 % |
| Gemma QAT HF QLoRA, val Kaggle | 500 | 174 | 35 (3) | 0 | 93,0 % | 65,2 % → 70,1 % |
| SmolVLM paulprt, texte Q4 simulé, test paulprt | 200 | 7 | 6 (3) | 0 | 97,0 % | 96,5 % → 99,5 % |
| SmolVLM GGUF Q8_0, val Kaggle | 50 | 3 | 3 (3) | 0 | 94,0 % | 94,0 % → 100,0 % |
| Gemma GGUF Q4_0, val Kaggle | 50 | 19 | 9 (8) | 0 | 82,0 % | 62,0 % → 75,6 % |
| Gemma QAT GGUF Q4_0, val Kaggle | 50 | 50 | 43 (1) | 0 | 14,0 % | 0,0 % → 0,0 % |
| Gemma Kaggle, test paulprt | 100 | 94 | 42 (20) | 0 | 58,0 % | 6,0 % → 10,3 % |
| Gemma paulprt, test Kaggle | 500 | 500 | 407 (30) | 0 | 18,6 % | 0,0 % → 0,0 % |
| SmolVLM Kaggle, 15 plateaux | 15 | 10 | 10 (10) | 0 | 33,3 % | 33,3 % → 100,0 % |
| Gemma Kaggle, 15 plateaux | 15 | 11 | 6 (3) | 0 | 60,0 % | 26,7 % → 44,4 % |

- **Aucune bonne réponse n'est rejetée**, quel que soit le run (10 160 prédictions au total, dont
  beaucoup portent sur les mêmes images). Sur les 159 159 vraies positions des jeux (Kaggle, paulprt et
  les 15 plateaux), **16 (0,01 %)** seraient rejetées : 1 de Kaggle (train) et 15 de paulprt (14 train,
  1 val). Au moins un exemple par motif et par jeu a été relu : il s'agit bien de positions impossibles
  (par exemple 9 pions blancs ou plus).
- **Le validateur est bien plus utile quand le modèle se trompe beaucoup.** Dans les cas favorables, il
  reste peu d'erreurs à intercepter : Gemma sur le test Kaggle passe de 97,7 % à 98,3 % de précision
  avec 99,4 % de couverture. Sur ce jeu, 17 erreurs sur 23 passent quand même : ce sont des plateaux
  plausibles mais faux.
- **Sur des plateaux inconnus, il ne suffit pas.** Gemma entraîné sur Kaggle n'a que 10,3 % de
  précision sur les réponses acceptées de paulprt (58 % de couverture). Quand presque tout est faux,
  accepter une réponse ne dit pas grand-chose.
- Une partie des rejets vient des FEN mal formés, déjà comptés dans « FEN valides ».
- Le validateur peut aussi rejeter la bonne réponse sur une photo d'un plateau impossible : utile
  contre les erreurs de lecture, moins pour des exercices artificiels.
- **Ne pas faire la moyenne de ces lignes :** les mêmes images reviennent dans plusieurs runs.

## 8. Recalcul des scores publiés

`scripts/published_ci.py` a recalculé les 35 scores publiés des sections 1 à 5 (exact, et cases quand
elles sont publiées), sans modèle. Pour chaque fichier, il a d'abord vérifié que les cibles sont bien
les premières images du jeu déclaré dans `configs/datasets/`.

- **Un seul écart, un arrondi :** Gemma QAT Q4_0 ([section 3](quantization.md#3-gguf-avec-llamacpp)) obtient exactement 79,25 % de cases. Le
  tableau indique 79,2 % ; l'arrondi au supérieur donnerait 79,3 %. Le chiffre publié reste tel quel.
- **Gemma QAT Q4_0 ne lit presque rien :** sur les **cases occupées**, sa précision est de 20,7 % et son
  rappel de 11,8 %, contre 99,8 % et 98,4 % en Q8_0. Les 79,2 % de cases viennent surtout des cases
  vides.
- **Même effet hors distribution :** Gemma entraîné sur paulprt a 70,6 % de cases justes sur Kaggle,
  mais seulement 22,7 % de précision et 24,7 % de rappel sur les cases occupées.
- **À n = 50, les IC sont larges :** SmolVLM a [89,5 ; 99,6] en Q4_K_M et [83,8 ; 97,9] en Q8_0.
- **Outil :** `python -m image2fen.eval --backend predictions|hf|gguf --dataset configs/datasets/<jeu>.yaml …`
  écrit `report.json` et `report.md`. Seul le backend `predictions` a tourné sur de vraies données. Les
  backends `hf` et `gguf` n'ont **pas encore été exécutés** avec un modèle.

## 9. Combien d'images pour distinguer 90 % de 95 % ?

Calculs : `python scripts/sample_size.py` (IC de Wilson à 95 %, images supposées indépendantes ; tailles
testées par multiples de 20, pour que 90 % et 95 % tombent juste).

| Question | n minimal |
|---|---|
| Un modèle à **95 % observés** : borne basse au-dessus de 90 % | **140** |
| Un modèle à **90 % observés** : borne haute sous 95 % | **80** |
| Deux modèles à 90 % et 95 % observés : IC **sans chevauchement** | **440 par modèle** |
| Deux modèles de vrais taux 90 % et 95 %, images différentes : détecter l'écart **8 fois sur 10** (test bilatéral à 5 %, approximation normale) | **435 par modèle** |

- **Avec 30 à 50 photos, on ne peut pas faire la différence.** À n = 50, 45/50 donne [78,6 ; 95,7] et
  48/50 donne [86,5 ; 98,9]. À n = 30, 27/30 donne [74,4 ; 96,5] et 29/30 donne [83,3 ; 99,4]. Ces
  photos peuvent seulement montrer un gros échec.
- À n = 15 (les plateaux Lichess/Chess.com), 14/15 est le score le plus proche à la fois de 90 % et de
  95 %.
- Les deux premières lignes partent d'un score **déjà observé**. Elles ne garantissent pas la conclusion :
  le score observé change d'un échantillon à l'autre.
- Deux IC qui ne se chevauchent pas sont une règle plus stricte que nécessaire. Si les deux modèles lisent
  les **mêmes** images, un test apparié (McNemar) demande souvent moins d'images. Le nombre dépend de
  celles où un seul des deux se trompe : il n'est pas calculé ici.
- Les photos d'un même échiquier ne sont pas indépendantes : il en faut davantage.
- `scripts/render_ood.py` peut produire des centaines d'images de synthèse (thèmes, rotation, perspective,
  lumière, flou). **Ce ne sont pas des photos** : un bon score dessus ne prouve rien sur de vraies photos.
  Le jeu n'a pas encore été généré et aucun modèle n'a été évalué dessus. Protocole pour de vraies
  photos : [docs/annotation_guide.md](annotation_guide.md).

## 11. Baseline : CNN sur les 64 cases (02/12/2026)

`scripts/train_cnn_baseline.py` : petit CNN (289 133 paramètres, **1,17 Mo** en float32) qui classe
chacune des 64 cases (13 classes). Il a été entraîné sur les **10 000 mêmes images Kaggle** que les VLM,
pendant 5 epochs, en **4 min 46 s** sur la Quadro RTX 5000. La val (n = 500) atteint 100 % aux epochs 4
et 5 ; c'est la dernière epoch qui est gardée, sans sélection sur les jeux de test. Un seul run (graine
0). Rapports : `results/eval/cnn_*/report.json` et `results/eval/cnn_metrics.json`. Le modèle est dans
`outputs/`, hors git.

| Jeu | n | Exact [IC 95 %] | Cases | VLM non convertis, même jeu (sections [1](#1-entraînement-et-test-sur-kaggle) et [5](#5-hors-distribution)) |
|---|---|---|---|---|
| Kaggle test | 1 000 | **100 % [99,6 ; 100]** (1 000/1 000) | 100 % | SmolVLM 99,8 % [99,3 ; 99,9], Gemma 97,7 % [96,6 ; 98,5] |
| paulprt test | 500 | 1,4 % [0,7 ; 2,9] (7/500) | 68,0 % | entraînés sur Kaggle, n = 100 : SmolVLM 0 %, Gemma 6 % |
| 15 plateaux Lichess/Chess.com | 15 | **13/15 [62,1 ; 96,3]** | 99,6 % | SmolVLM 5/15, Gemma 4/15 |

- **Temps CPU :** environ **52 ms par image** (médiane sur 100 images, 2 threads), avec le décodage et le
  redimensionnement mais sans le démarrage de Python. Ce n'est **pas comparable** aux 10 à 33 s par image
  de `llama-mtmd-cli` ([section 10](quantization.md#10-réévaluation-gguf-avec-le-prétraitement-aligné-02122026)), qui recharge le modèle à chaque image.
- **Sur Kaggle, le CNN égale au moins les VLM**, pour un modèle environ 200 fois plus petit que SmolVLM en
  GGUF (229 Mo). Les IC de SmolVLM et du CNN se chevauchent.
- **Sur les 15 plateaux, le CNN fait mieux que les VLM (13/15 contre 5/15 et 4/15), mais avec des
  réserves importantes :**
  - n = 15, donc **l'IC est très large** ;
  - ce sont des **rendus numériques nets, recadrés exactement sur les 64 cases**. C'est la situation idéale
    pour un modèle qui découpe l'image en 64 carrés égaux ;
  - le CNN ne sait pas trouver un plateau dans une image plus grande, et une bordure, une perspective ou un
    recadrage approximatif décalent ses cases.
- **Sur paulprt, il échoue comme les VLM entraînés sur Kaggle** : 68 % des cases, mais seulement 38 % de
  précision et 35 % de rappel sur les cases occupées.
- **Aucune vraie photo n'a été testée** : ces chiffres ne disent rien du cas réel (photo d'un échiquier ou
  d'un livre). Voir `docs/annotation_guide.md` et la [section 9](#9-combien-dimages-pour-distinguer-90--de-95--).
