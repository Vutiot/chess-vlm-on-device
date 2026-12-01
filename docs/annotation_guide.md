# Annoter de vraies photos d'échiquiers

But : un jeu de **test** de 30 à 50 vraies photos, jamais utilisé pour entraîner, choisir un modèle ou
régler un paramètre. Pour l'instant, `data/ood_photos.csv` est vide : aucune photo n'a été prise.

**30 à 50 photos montrent les gros échecs, mais ne départagent pas 90 % et 95 %** (voir la section 9 de
`results/README.md`).

## 1. Choisir les positions

- Une position différente par photo : ouvertures, milieux de partie, finales, plateaux presque vides.
  Garder aussi les cas difficiles.
- Faire apparaître chaque type de pièce de chaque couleur dans au moins 10 photos, sur des cases claires
  et des cases foncées.
- Utiliser des positions possibles aux échecs : le validateur fait abstenir l'application sur les autres.
- Ne rien reprendre de Kaggle, de paulprt ou des 15 plateaux.

## 2. Prendre les photos

| À varier | Répartition conseillée |
|---|---|
| Support | environ la moitié de vrais échiquiers, le reste en livres et écrans |
| Échiquiers et jeux de pièces | au moins 3 ; pas plus de 15 photos avec le même |
| Lumière | jour, lampe, ombre, reflet |
| Angle | environ un tiers vu de dessus, un tiers légèrement incliné, un tiers plus incliné (45° au maximum) |
| Téléphone | 2 si possible, dont le Pixel 8 Pro |

- **Les blancs sont en bas** : la case a1 (foncée) est en bas à gauche. Vérifier la couleur de a1 avant
  chaque photo.
- Les 64 cases sont visibles et nettes, sans main ni objet devant.
- Appareil photo standard : pas de filtre, de mode portrait ni de retouche.
- **Vie privée :** ni visage, ni nom, ni écran personnel. Supprimer les métadonnées, dont la position
  GPS (étape 3).
- **Droits :** ne photographier que ce que l'on a le droit d'utiliser. Les pages de livres et les écrans
  d'applications peuvent être protégés. Ne pas publier ces photos sans avoir vérifié leurs droits.

## 3. Cadrer et enregistrer

1. Garder l'original hors de git, sans le modifier.
2. Recadrer en un rectangle droit, le plus près possible des 64 cases, **sans en couper**. Ne pas
   redresser la perspective : l'application ne le fait pas. Un bord fin reste acceptable.
3. Appliquer la rotation EXIF, puis enregistrer en PNG **sans métadonnées**, par exemple
   `001_bois_lampe.png`, dans `~/data/image2fen/ood_photos/`. Ne pas redimensionner : l'évaluation
   s'en charge.
4. Calculer l'empreinte du fichier final : `sha256sum 001_bois_lampe.png`.

Le recadrage fait partie du protocole : les scores ne diront rien de la détection du plateau.
L'évaluation met l'image au carré. Un cadrage plus large que haut est donc déformé, comme dans la démo.

## 4. Remplir le CSV

Une ligne par photo dans `data/ood_photos.csv`, en UTF-8, avec la virgule comme séparateur. Mettre un
champ entre guillemets s'il contient une virgule.

| Colonne | Contenu |
|---|---|
| `image` | nom du fichier recadré, sans dossier |
| `source` | `board` (vrai échiquier), `book` ou `screen` |
| `board`, `pieces` | nom court du plateau et du jeu de pièces (`bois1`, `staunton1`) |
| `fen` | **position des pièces seulement**, de la rangée 8 à la rangée 1 ; pas de trait ni de roque |
| `sha256` | empreinte du fichier recadré |
| `device` | modèle du téléphone |
| `light` | `day`, `lamp`, `shadow` ou `glare` |
| `angle` | `top`, `slight` ou `steep` |
| `annotator_1`, `annotator_2` | initiales ou pseudonymes, jamais un nom complet |
| `notes` | difficulté, désaccord corrigé, etc. |

Exemple (à ne pas copier dans le CSV) :

```csv
001_bois_lampe.png,board,bois1,staunton1,8/8/4k3/8/2K5/8/3P4/8,<sha256>,Pixel 8 Pro,lamp,slight,A,B,
```

## 5. Vérifier deux fois chaque FEN

1. **Première saisie :** l'annotateur 1 place les pièces dans un éditeur de position et copie le FEN.
   Si la position vient d'un FEN connu, il vérifie quand même la photo : une pièce a pu être mal posée.
2. **Deuxième saisie, indépendante :** l'annotateur 2 refait le FEN **à partir de la photo seule**, sans
   voir le premier. Seul, refaire la saisie au moins 24 h plus tard, dans un autre ordre, et l'écrire
   dans `notes`.
3. **Comparaison :** comparer les FEN case par case. En cas de désaccord, revoir la photo ensemble et
   noter la correction. Noter aussi le nombre de désaccords sur l'ensemble du jeu.
4. **Photo ambiguë** (pièce impossible à reconnaître même pour un humain) : l'exclure **avant** de
   lancer un modèle, et garder une trace de l'exclusion. **Ne jamais utiliser la réponse d'un modèle pour
   écrire ou corriger un FEN.** Si une erreur de FEN apparaît après l'évaluation, la corriger, l'écrire
   dans `notes`, puis réévaluer tous les modèles.
5. **Contrôle automatique :** il ne trouve que les positions impossibles et les fichiers modifiés, pas
   les pièces mal lues.

```bash
PYTHONPATH=src python - <<'PY'
import csv, hashlib, pathlib
from image2fen.validate import validate
folder = pathlib.Path("~/data/image2fen/ood_photos").expanduser()
rows = list(csv.DictReader(open("data/ood_photos.csv", newline="", encoding="utf-8")))
assert len({r["image"] for r in rows}) == len(rows), "image en double"
for r in rows:
    assert "/" in r["fen"] and " " not in r["fen"], (r["image"], "position des pièces seulement")
    assert validate(r["fen"]).valid, (r["image"], validate(r["fen"]).reason)
    assert hashlib.sha256((folder / r["image"]).read_bytes()).hexdigest() == r["sha256"], r["image"]
    assert r["annotator_1"] and r["annotator_2"], (r["image"], "deux saisies obligatoires")
print(len(rows), "photos vérifiées")
PY
```

## 6. Évaluer

Figer le CSV dans un commit **avant** la première évaluation, puis lancer par exemple :

```bash
python -m image2fen.eval --backend gguf --dataset configs/datasets/ood_photos.yaml \
    --model <modele.gguf> --mmproj <mmproj.gguf> --config configs/smolvlm_256m.yaml \
    --template configs/smolvlm.jinja --out-dir outputs/eval/ood_photos_smolvlm
```

Publier `n`, l'IC et les résultats par `source` et par `angle`. Le rapport ne fait pas ce découpage : il
faut le calculer à partir de `predictions.jsonl` et du CSV, et ces groupes seront très petits. Les photos
d'un même échiquier se ressemblent : l'IC de Wilson, qui les suppose indépendantes, est alors trop étroit.
