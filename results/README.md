# Résultats Image2FEN

Matériel : Quadro RTX 5000 (16 Go) pour l'entraînement et l'évaluation HF/PEFT ; CPU de la même VM
(2 threads) pour les GGUF. **Rien n'a été mesuré sur téléphone.**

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

- Les scores « avant fine-tuning » viennent de deux runs séparés du modèle de base :
  `smolvlm-256m-fen_20261109-1045` et `gemma4-e2b-fen_20261109-0743`.
- Temps d'entraînement : SmolVLM 40 min, Gemma 1 h 42. L'entraînement de SmolVLM a tourné pendant la
  validation de Gemma sur le même GPU : ses 40 min sont sans doute un peu surestimées.
- Le **99,8 %** vaut pour le modèle **non converti** (HF/PEFT) et **uniquement sur Kaggle** : les
  versions GGUF sont évaluées à part (section 3), les autres styles de plateau aussi (section 5).
- Pas de surapprentissage visible : moins de 1 point d'écart entre train et test.
- Pas de fuite : aucun chemin d'image ni FEN commun entre train (78 000 images, donc aussi les 10 000
  utilisées), val (2 000) et test (20 000).

![Métriques finales](plots/metrics_10k_kaggle.png)

*Runs du 09/11/2026 (ceux du tableau) : train n = 200, val n = 500, test n = 1 000.*

![Loss train/eval](plots/loss_train_eval_10k_kaggle.png)

*Autres runs : relances du 20/11/2026 avec une loss de validation toutes les 25 steps (200 images),
`smolvlm-256m-fen_20261120-1351` et `gemma4-e2b-fen_20261120-1447`. Elles obtiennent 99,2 % et 97,2 %
exact en val (n = 500).*

## 2. Unsloth contre Hugging Face

Données : mêmes 10 000 images Kaggle. Split : **val, n = 500**, modèles non convertis. Gemma est ici la
version **QAT**, pas celle de la section 1. Le temps inclut une loss de validation (200 images) toutes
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

![Unsloth vs HF](plots/unsloth_vs_hf_10k_kaggle.png)

*Mêmes runs que le tableau. L'axe du temps est estimé au prorata des steps.*

## 3. GGUF avec llama.cpp

Split : **val Kaggle, n = 50** (les 50 premières images), CPU de la VM, vision (mmproj) en **Q8_0**
pour toutes les lignes. **À n = 50, une image vaut 2 points** : de petits écarts, comme 98 % contre
94 % ou 96 %, ne permettent pas de classer les modèles.

Runs : SmolVLM = `smolvlm-256m-fen_20261109-0943` (section 1) ; Gemma d'origine =
`gemma4-e2b-fen_20261120-1447` (la relance, **pas** le run testé sur 1 000 images) ; Gemma QAT =
`gemma4-e2b-qat-fen_20261120-1742` (Unsloth QLoRA, section 2).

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
GGUF : ces chiffres ne se comparent pas à ceux de la section 3.

| Partie quantisée | 16-bit (référence) | Q8_0 | Q4 |
|---|---|---|---|
| Texte | 99,5 % [97,2 ; 99,9] | 99,5 % [97,2 ; 99,9] | **96,5 %** (−3 points) [93 ; 98,3] |
| Vision | 99,5 % [97,2 ; 99,9] | 99,5 % [97,2 ; 99,9] | **100 %** (sans perte) [98,1 ; 100] |

Score : exact. À n = 200, une image vaut 0,5 point : l'écart entre 99,5 % et 100 % est d'une seule image.

## 5. Hors distribution

Chaque modèle maîtrise le style sur lequel il a été entraîné et s'effondre ailleurs. Modèles non
convertis. Les modèles entraînés sur Kaggle sont ceux de la section 1.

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

## 6. Reproductibilité

- **Dépendances :** `requirements-lock.txt` et `pyproject.toml` donnent les versions installées sur la
  VM le 01/12/2026. Le venv n'a pas été figé au moment des runs de novembre : rien ne prouve qu'il
  était identique à cette date.
- **Modèles de base :** les révisions sont épinglées dans `src/image2fen/revisions.py`, à partir du
  cache Hugging Face de la VM.
  - SmolVLM : le cache contient deux révisions. Les dates des snapshots et le template enregistré avec
    les adapters indiquent que les runs du 09/11 (test, paulprt, GGUF) ont utilisé `7e3e67ed`, la
    version épinglée, et ceux du 20/11 `d039ab0d`. Les poids et les réglages d'image sont les mêmes ;
    le template ne change que pour des contenus en texte brut, que ce projet n'utilise pas. Les
    prompts sont donc identiques.
  - Gemma d'origine en QLoRA : en 4-bit, Unsloth remplace `unsloth/gemma-4-E2B-it` par
    `unsloth/gemma-4-E2B-it-unsloth-bnb-4bit` et ignore la révision demandée. Le code demande donc
    directement ce second dépôt, celui que citent les adapters.
  - Gemma 4 E4B n'est pas dans le cache : aucune révision n'est épinglée (avertissement au chargement).
  - **Limite :** quand Unsloth charge un dossier LoRA (`evaluate.py`, `export_gguf.py`, `eval_loss.py`,
    `sim_quant.py`), il prend le modèle de base **sans révision**. `merge_lora.py` et
    `merge_lora_manual.py` utilisent bien la révision épinglée.
- **llama.cpp :** commit `5f837145d86ecc62333f3b83835c64275fdaa90e`, cloné sur la VM le 20/11/2026 et
  inchangé depuis.
- **paulprt :** le code de préparation d'origine n'a pas été retrouvé. `scripts/prepare_paulprt.py` a
  été reconstitué à partir des fichiers parquet et des manifestes utilisés. Il redonne exactement val
  et test. Pour train, il redonne les mêmes 56 144 lignes **dans un autre ordre**, car le mélange
  d'origine reste inconnu. Les images sont les octets des parquets (600 images comparées, identiques).
- **15 plateaux Lichess/Chess.com :** `data/ood15.csv` donne pour chacun le nom, la source, le thème, le
  FEN et le SHA-256 de l'image. Ni les images ni les URL d'origine ne sont dans le dépôt : le code et
  les URL qui les ont générées n'ont pas été retrouvés.
- **Graphes :** `scripts/plot_10k_kaggle.py` et `scripts/plot_unsloth_vs_hf.py` ne lisent que
  `results/` et écrivent dans `results/plots/`. `scripts/extract_run_metrics.py` recrée
  `results/run_metrics.json` à partir des logs (hors git). `loss_10k_kaggle.png` n'a pas de script dans
  le dépôt.
- **GGUF :** `results/checksums.sha256` donne le SHA-256 des 9 fichiers évalués en section 3 (6 modèles
  de texte et 3 mmproj Q8_0). Depuis la racine du dépôt, avec les fichiers dans `outputs/` :
  `sha256sum -c results/checksums.sha256`.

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

- **Un seul écart, un arrondi :** Gemma QAT Q4_0 (section 3) obtient exactement 79,25 % de cases. Le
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
  photos : [docs/annotation_guide.md](../docs/annotation_guide.md).

## 10. Réévaluation GGUF avec le prétraitement aligné (02/12/2026)

`scripts/run_after_reboot.sh` (`scripts/eval_gguf.py` corrigé, `python -m image2fen.eval --backend gguf`) :
**val Kaggle, n = 50** (les 50 mêmes images qu'en section 3), CPU de la VM, 2 threads. Prétraitement aligné
sur HF : même redimensionnement, même prompt, template SmolVLM exact, 96 tokens au maximum. Les rapports
sont dans `results/eval/<nom>/report.json`. Les sorties brutes de llama.cpp (`predictions.jsonl`) restent
hors git. **Les chiffres de la section 3 ne changent pas.**

| Modèle | mmproj | Exact [IC 95 %] | Cases [IC 95 %] | FEN valides | FEN tronqués | Temps par image |
|---|---|---|---|---|---|---|
| SmolVLM-256M Q8_0 | Q8_0, 2048 px (celui de la section 3) | 94 % [83,8 ; 97,9] | 94,0 % [86 ; 100] | 94 % | 2 | ~33 s |
| SmolVLM-256M Q8_0 | **Q8_0 corrigé, 1024 px** | **98 % [89,5 ; 99,6]** | 98,0 % [94 ; 100] | 98 % | **0** | **~10 s** |
| Gemma 4 E2B QAT Q4_0 | Q8_0 | 0 % [0 ; 7,1] | 79,1 % [74,84 ; 82,22] | 98 % | 0 | ~15 s |
| Gemma 4 E2B d'origine Q4_0 | Q8_0 | 62 % [48,2 ; 74,1] | 84,3 % [73,94 ; 92,88] | 86 % | 2 | ~16 s |

Temps par image : durée de chaque étape dans `logs/run_after_reboot.log`, divisée par 50. Ce temps
comprend le rechargement du modèle par `llama-mtmd-cli` à chaque image.

- **Avec l'ancien mmproj, le nouveau prétraitement redonne exactement le score de la section 3** pour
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

## 11. Baseline : CNN sur les 64 cases (02/12/2026)

`scripts/train_cnn_baseline.py` : petit CNN (289 133 paramètres, **1,17 Mo** en float32) qui classe
chacune des 64 cases (13 classes). Il a été entraîné sur les **10 000 mêmes images Kaggle** que les VLM,
pendant 5 epochs, en **4 min 46 s** sur la Quadro RTX 5000. La val (n = 500) atteint 100 % aux epochs 4
et 5 ; c'est la dernière epoch qui est gardée, sans sélection sur les jeux de test. Un seul run (graine
0). Rapports : `results/eval/cnn_*/report.json` et `results/eval/cnn_metrics.json`. Le modèle est dans
`outputs/`, hors git.

| Jeu | n | Exact [IC 95 %] | Cases | VLM non convertis, même jeu (sections 1 et 5) |
|---|---|---|---|---|
| Kaggle test | 1 000 | **100 % [99,6 ; 100]** (1 000/1 000) | 100 % | SmolVLM 99,8 % [99,3 ; 99,9], Gemma 97,7 % [96,6 ; 98,5] |
| paulprt test | 500 | 1,4 % [0,7 ; 2,9] (7/500) | 68,0 % | entraînés sur Kaggle, n = 100 : SmolVLM 0 %, Gemma 6 % |
| 15 plateaux Lichess/Chess.com | 15 | **13/15 [62,1 ; 96,3]** | 99,6 % | SmolVLM 5/15, Gemma 4/15 |

- **Temps CPU :** environ **52 ms par image** (médiane sur 100 images, 2 threads), avec le décodage et le
  redimensionnement mais sans le démarrage de Python. Ce n'est **pas comparable** aux 10 à 33 s par image
  de `llama-mtmd-cli` (section 10), qui recharge le modèle à chaque image.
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
  d'un livre). Voir `docs/annotation_guide.md` et la section 9.


## 12. Pixel 8 Pro : SmolVLM 1024 px sur le CPU du téléphone (03/12/2026)

Bundle `outputs/pixel_bundle` (les 50 images de val des sections 3 et 10, GGUF Q4_K_M et Q8_0, mmproj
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
  section 13) ; la génération prend environ 0,5 s.
- **Conditions défavorables, non représentatives d'un usage optimal** : téléphone branché sur l'USB du PC
  (batterie « not charging », 46 → 43 %), fréquences plafonnées (cœurs big 1,6 à 2,1 GHz pour 2,9 GHz au
  maximum, mid 1,3 à 1,6 GHz pour 2,4), peau 39 → 41 °C, RAM presque pleine. Écran maintenu allumé.
- GPU et modèle 512 px : voir section 15.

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
| 1024 px, Q8_0 | GGUF, val n = 50 (section 10) | 98 % | 98,0 % | serveur VM : 9,8 s |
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
  sur le téléphone en section 15.
- Taille : LLM 125 Mo (Q4_K_M) ou 175 Mo (Q8_0), mmproj Q8_0 104 Mo.
- Téléphone : **mesuré en section 15** (6,5 s par image sur le CPU, 4,3 s sur le GPU avec le patch). Avant la mesure (téléphone indisponible) : Le bundle `outputs/pixel_bundle_512` est prêt, avec
  `SHA256SUMS`. Estimation par le nombre de passes d'encodeur, dans les conditions de la section 12 :
  environ 13 à 15 s par image sur le CPU du Pixel sans le patch (5 → 2 passes), environ 7 s avec le patch
  (1 passe). Non mesuré.
- Build Android avec le backend **Vulkan** (même commit, API 33, CPU en repli) : `~/llama.cpp-android-vulkan`
  sur la VM, en-têtes Khronos Vulkan-Headers v1.3.275 en local, en-têtes SPIR-V du NDK. Testée sur le
  téléphone avec le patch en section 15.

## 14. Gemma 4 E2B en GGUF K-quant avec imatrix (03/12/2026)

Modèle : **`gemma4-e2b-fen_20261109-0759`**, le run de la section 1 (97,7 % sur le test Kaggle,
n = 1 000). LoRA fusionnée à la main (`scripts/merge_lora_manual.py`, 319 paires), conversion bf16 puis
`llama-quantize` avec une **imatrix**. Les embeddings de tokens et la sortie restent en Q8_0.

**Limite de l'imatrix :** `llama-imatrix` ne lit que du texte à ce commit. Elle a été calculée sur
**100 exemples d'entraînement** (jamais val ni test), au format du template de chat (prompt + FEN cible),
**sans les tokens d'image**. Les activations des tokens d'image n'y sont donc pas représentées.

Évaluation : `scripts/eval_gguf.py`, **val Kaggle n = 50** (mêmes images que les sections 3 et 10),
mmproj Q8_0, `--image-min-tokens 256 --image-max-tokens 256`, CPU de la VM, **4 threads** (les sections 3
et 10 utilisent 2 threads). Temps par image : `llama-mtmd-cli` recharge le modèle à chaque image.

| Quant | Taille LLM | Taille avec mmproj Q8_0 | Exact [IC 95 %] | Cases | Temps/image |
|---|---|---|---|---|---|
| Q4_0, sans imatrix (run 1447, section 3) | 3,35 Go | 3,91 Go | 62 % [48,2 ; 74,1] | 82,7 % | ~16 s (2 threads) |
| Q8_0 (run 1447, section 3) | 4,95 Go | 5,50 Go | 98 % [89,5 ; 99,6] | 99,97 % | — |
| **Q4_K_M + imatrix** | 4,08 Go | 4,64 Go | **98 %** [89,5 ; 99,6] | 99,97 % | 10,8 s |
| Q5_K_M + imatrix | 4,28 Go | 4,84 Go | 96 % [86,5 ; 98,9] | 99,91 % | 9,7 s |
| Q6_K + imatrix | 4,50 Go | 5,05 Go | 100 % [92,9 ; 100] | 100 % | 9,8 s |
| **Q4_K_M + imatrix, embeddings par couche en Q4_K** | **2,91 Go** | **3,47 Go** | **98 %** [89,5 ; 99,6] | 99,97 % | 10,5 s |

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
- Pas encore mesuré : le téléphone ; le mode serveur sur la VM.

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

## 15. Pixel 8 Pro : SmolVLM 512 px avec le patch 1 passe, CPU et GPU Vulkan (03/12/2026)

Modèle : SmolVLM 512 px de la section 13, **Q4_K_M**, mmproj Q8_0, bundle `outputs/pixel_bundle_512` (les
mêmes 50 images de val). Binaires Android compilés depuis `~/llama.cpp-onepass` (commit `5f83714` + patch
de la section 13), CPU seul (`llama-server-onepass`) ou backend Vulkan (`llama-server-vulkan-onepass`, CPU en
repli). Même protocole que la section 12 : serveur lancé par `adb shell`, requêtes depuis le PC Windows par
`adb forward`, mode serveur, 4 threads, 1 requête de chauffe exclue, décodage glouton. Résultats bruts
(`predictions.jsonl`, `run_info.json`) dans `outputs/pixel_bundle_512/results/phone/` (hors git).

| Run (Pixel 8 Pro) | Exact | Latence médiane (p90) | Prompt + image | Génération | Débit génération |
|---|---|---|---|---|---|
| 1024 px, CPU (section 12, rappel) | 49/50 | 35,0 s (43,6 s) | 34,0 s (352 tokens) | 0,53 s | 59 tokens/s |
| **512 px + patch, CPU** | **50/50** [92,9 ; 100] | **6,5 s** (13,7 s) | 6,0 s (86 tokens) | 0,32 s | 104 tokens/s |
| **512 px + patch, Vulkan `-ngl 99`** (Mali-G715) | **50/50** [92,9 ; 100] | **4,3 s** (4,6 s) | 2,9 s (86 tokens) | 1,17 s | 26 tokens/s |
| 512 px + patch, Vulkan, essai de 3 images | 3/3 | 4,5 s | 2,9 s | 1,25 s | 24 tokens/s |
| Hybride : encodeur Vulkan, LLM CPU (`-ngl 0`) | 8/9 (arrêté) | 55 s | 23 s | 39 s | 0,8 tokens/s |
| Hybride `-ngl 0 --no-host`, 3 images | 3/3 | 7,6 s | 5,7 s | 1,0 s | 35 tokens/s |
| Hybride `-ngl 0 --no-host --no-op-offload`, 3 images | 3/3 | 10,4 s | 9,0 s | 1,3 s | 24 tokens/s |

- **512 px + patch : 35 s → 4,3 s par image sur le téléphone (environ 8 fois plus rapide), 50/50 exacts**
  sur CPU comme sur GPU. Les deux runs donnent exactement les mêmes 50 FEN que la VM avec le patch (section 13, Q4_K_M, run `20261203-130817`).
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
- **Conditions** (mêmes réserves qu'en section 12) : téléphone branché sur l'USB du PC (« not charging »),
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
  pris. Les runs de la section 12 et le run CPU ci-dessus ont été vérifiés (pas de `couldn't bind`).
- Pas encore mesuré : téléphone sur secteur ou sur batterie seule (hors USB du PC), autres nombres de threads,
  Gemma 4 E2B sur le téléphone.

## 16. Graphes des résultats intermédiaires (03/12/2026)

Avant tout nettoyage de `outputs/` (154 Go), les petits fichiers utiles ont été copiés dans
**`results/archive/`** en gardant l'arborescence (`outputs/<run>/...` et `logs/...`), sans aucun poids :
`trainer_state.json` de chaque checkpoint, `*_preds.jsonl`, `*metrics*.json`, logs d'évaluation GGUF
(`gguf_*val50.{log,jsonl}`), runs du banc Pixel (`pixel_bundle*/results`, `bundle_info.json`,
`manifest.jsonl`). Soit 205 fichiers, 6,9 Mo. Les tailles des GGUF sont mises en cache dans
`results/archive/gguf_sizes.json`. Les graphes peuvent donc être refaits sans les poids. Les `*.jsonl` et
`*.log` de l'archive contiennent des chemins locaux et restent hors git (même règle que
`results/eval/*/predictions.jsonl`). Les `trainer_state.json`, métriques et `run_info.json` sont versionnés.

Script : `scripts/plot_intermediate.py` (CPU, quelques secondes), qui écrit dans `results/plots/` :

| Graphe | Contenu |
|---|---|
| `a_loss_curves.png` | loss d'entraînement (moyenne glissante sur 5 logs) et loss d'évaluation de tous les runs |
| `b_accuracy_by_checkpoint.png` | exact match par checkpoint : SmolVLM paulprt (run d'early stopping, 9 checkpoints) et Gemma paulprt |
| `c_quant_tradeoff.png` | val50 : exact match, taille du GGUF et latence, par quantification, sur la VM et sur le Pixel 8 Pro |
| `d_confusion_gemma0759.png` | matrice de confusion par case de Gemma 0759 : GGUF Q4_K_M imatrix (val50) et HF (test Kaggle n = 1 000) |

Les chiffres derrière les graphes sont dans `results/plots/intermediate_summary.json`.

- **Courbes de loss** : tous les runs Kaggle 10k convergent vers environ 2-3e-3 en 625 pas, sauf
  `gemma4-e2b-qat-fen-hf_20261121-0053`, qui plafonne vers 3e-2. Les loss d'évaluation (runs du 20-21/11)
  suivent les loss d'entraînement, sans signe de sur-apprentissage sur 1 epoch. SmolVLM HF full fine-tune
  (`hf-full`) descend plus bas que les LoRA (eval 8,4e-4 contre environ 2e-3).
- **Par checkpoint (paulprt)** : sur val (n = 200), SmolVLM passe de 16 % à 300 pas à 99,5 % à 2 700 pas, avec
  un creux à 1 500 pas (87 %). **Sur les 15 vraies photos, aucun checkpoint ne dépasse 27 %** (1 200 pas), et
  Gemma paulprt reste entre 7 et 13 % : la précision sur val ne dit rien du passage aux vraies photos.
- **Quantification** : les quants K avec imatrix de Gemma 0759 restent à 96-100 %, contre 62 % (et 0 % pour
  QAT) en Q4_0 sans imatrix. La version « ple4 » (3,47 Go avec mmproj) est la plus petite sans perte mesurée.
  Côté SmolVLM, 512 px + patch « 1 passe » est le plus rapide sur la VM comme sur le téléphone.
- **Confusions (Gemma 0759)** : en GGUF Q4_K_M sur val50, 1 case fausse sur 3 200 (une dame blanche lue
  comme cavalier blanc). En HF sur le test Kaggle, 37 cases fausses sur 63 936, surtout des confusions de
  couleur (`R`→`r`, `B`→`b`, `n`→`N`) et des pièces oubliées ou ajoutées (case vide).
- Non disponible : précision des checkpoints intermédiaires des runs Kaggle 10k (500 pas). Ils n'ont jamais
  été évalués, et le checkpoint 625 est le modèle final, déjà évalué.

### Mesure homogène à 4 threads (03/12/2026)

`scripts/eval_quants_4threads.sh` réévalue sur val50, dans les mêmes conditions (CPU de la VM seule,
4 threads, `scripts/eval_gguf.py`, donc `llama-mtmd-cli` qui recharge le modèle à chaque image), tous les
GGUF de Gemma 0759 (y compris le **bf16**, jamais évalué avant) et de SmolVLM. Logs dans
`results/archive/logs/lat4_*` (hors git). Le graphe `c_quant_tradeoff.png` utilise ces mesures ; seuls les
runs Gemma 1447 et 1742 (Q4_0, Q8_0) restent à 2 threads (hachurés).

| Modèle | GGUF | Taille avec mmproj | Exact | Cases | s/image (4 threads) |
|---|---|---|---|---|---|
| Gemma 4 E2B 0759 | **bf16** | 9,83 Go | **100 %** | 100 % | 12,0 |
| Gemma 4 E2B 0759 | Q6_K imatrix | 5,05 Go | 100 % | 100 % | 10,2 |
| Gemma 4 E2B 0759 | Q5_K_M imatrix | 4,84 Go | 96 % | 99,91 % | 10,1 |
| Gemma 4 E2B 0759 | Q4_K_M imatrix | 4,64 Go | 98 % | 99,97 % | 10,6 |
| Gemma 4 E2B 0759 | Q4_K_M imatrix ple4 | 3,47 Go | 98 % | 99,97 % | 10,5 |
| SmolVLM 1024 px | Q4_K_M | 0,23 Go | 96 % | 97,97 % | 18,2 |
| SmolVLM 1024 px | Q8_0 | 0,28 Go | 94 % | 94,0 % | 18,1 |
| SmolVLM 512 px | Q4_K_M | 0,23 Go | 98 % | 99,97 % | 2,7 |
| SmolVLM 512 px | Q8_0 | 0,28 Go | 98 % | 99,97 % | 2,7 |
| SmolVLM 512 px, patch 1 passe | Q4_K_M | 0,23 Go | **100 %** | 100 % | **1,7** |
| SmolVLM 512 px, patch 1 passe | Q8_0 | 0,28 Go | **100 %** | 100 % | **1,7** |

- **Le bf16 de Gemma 0759 fait 100 %** : les quants imatrix perdent au plus 1 ou 2 images sur 50, écart que
  n = 50 ne permet pas de distinguer (IC qui se chevauchent).
- **À 4 threads, la quantification change peu la latence de Gemma** (10 à 12 s) : avec `llama-mtmd-cli`, le
  temps est dominé par le chargement du modèle et lencodeur dimage, pas par la taille des poids du LLM.
- **SmolVLM 1024 px : 18 s à 4 threads contre 36 s à 2 threads** (sections 3 et 10). SmolVLM 1024 px a 1 et
  2 réponses tronquées (Q4_K_M, Q8_0), qui expliquent une partie des 94-96 %. 512 px avec le patch reste le
  plus rapide, environ 10 fois plus rapide que 1024 px.
- La matrice de confusion GGUF de `d_confusion_gemma0759.png` utilise la réévaluation Q4_K_M à 4 threads
  (même résultat : 1 case fausse sur 3 200).
