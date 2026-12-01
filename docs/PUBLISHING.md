# Publier le dépôt : checklist

À suivre avant toute publication. **Rien de tout cela n'a été exécuté.** Ne pas rendre ce dépôt public :
son historique contient l'adresse email personnelle de l'auteur dans les commits, et un chemin local
d'un autre projet dans une ancienne version de `scripts/oneoff/queue_vram_unsloth.sh`. Les supprimer
des fichiers actuels ne les retire pas de l'historique. Il faut donc publier un **nouveau dépôt**, à
partir d'un snapshot en un seul commit.

## 1. Avant le snapshot

- [ ] **Clé W&B.** L'ancien notebook contenait une clé W&B en clair. Vérifier sur wandb.ai qu'elle est
      révoquée, sinon la révoquer. Vérification du 01/12/2026 sur tout l'historique git local :
      `wandb.login` n'y apparaît pas, `WANDB_API_KEY` n'apparaît que comme nom de variable dans du texte
      (`README.md` et `scripts/train.py`, commit `70cd5b1`), aucune clé n'a été trouvée et aucun
      notebook n'est versionné. Cela ne dit rien du notebook lui-même ni de ses autres copies.
- [ ] **Licences des données**, avant de publier la moindre image d'échiquier ou le moindre poids
      entraîné dessus : `koryakinp/chess-positions` (Kaggle), `paulprt/chess-board-to-fen` (indiqué
      CC BY-NC, à confirmer sur la page du dataset), rendus de Lichess et de Chess.com.
- [ ] La PR de corrections est fusionnée dans `main` et la CI est verte.

## 2. Créer le snapshot (en local, rien n'est publié)

Ce fichier est exclu du snapshot. À lancer depuis la racine du dépôt privé :

```bash
git fetch github main
SNAP=$(mktemp -d)
git archive github/main -- . ':(exclude)docs/PUBLISHING.md' | tar -x -C "$SNAP"
cd "$SNAP"
git init -q -b main
git config user.name "Al"
git config user.email "263234618+alexpcn7@users.noreply.github.com"
git add -A
git commit -q -m "Initial public release"
echo "Snapshot : $SNAP"
```

Le remote GitHub s'appelle `github` sur la VM. Dans un autre clone, remplacer `github` par le bon nom
(souvent `origin`).

## 3. Vérifier le snapshot

Depuis le dossier du snapshot :

```bash
git log --format='%h | %an <%ae> | %cn <%ce>'   # un seul commit, uniquement l'adresse noreply
git ls-files                                    # aucune image d'échiquier, aucun poids, aucun log
git grep -nIE '/tmp/claude|/home/[a-z]+/|/Users/|@(gmail|outlook|hotmail)\.' || echo "aucun chemin ni email trouvé"
git grep -nIE 'wandb\.login|WANDB_API_KEY'      # seulement des noms de variable, jamais de valeur
```

Relire chaque ligne trouvée. Les seules images attendues sont les graphes de `results/plots/`.

## 4. Publier (après accord explicite)

Choisir un nom différent de celui du dépôt privé, par exemple `image2fen-vlm`, puis, depuis le dossier
du snapshot :

```bash
gh repo create alexpcn7/image2fen-vlm --public --source=. --remote=origin --push
```

## 5. Après la publication

- [ ] Vérifier sur GitHub que l'historique contient un seul commit, avec l'adresse noreply, et que la
      CI est verte.
- [ ] Pour les commits faits sur github.com, activer « Keep my email addresses private » dans
      Settings → Emails. Dans les clones locaux, garder l'adresse noreply dans `git config user.email`.
- [ ] Laisser l'ancien dépôt privé.
