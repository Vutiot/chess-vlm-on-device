# Mesurer SmolVLM sur le Pixel 8 Pro

But : faire tourner le modèle GGUF sur le téléphone, **sur les mêmes images que la VM**, pour comparer
la latence et la précision. On ne prend pas de photo : les images sont celles du jeu de val Kaggle, déjà
redimensionnées sur la VM.

**Résultats : [pixel_results.md](pixel_results.md).** Les mesures ont été faites depuis Windows par `adb`
(section « Depuis Windows » plus bas). La voie Termux n'a pas été lancée : ses commandes viennent de la doc de
llama.cpp (`docs/android.md` au commit utilisé) et n'ont pas été vérifiées sur un Pixel.

## Ce qui est comparé

| | VM (référence) | Téléphone |
|---|---|---|
| Images | les 50 premières de val Kaggle, 512×512 px, PNG | les mêmes fichiers (SHA-256 vérifiés) |
| Modèle | SmolVLM-256M Q4_K_M (et Q8_0) + mmproj Q8_0 réglé à 1024 px | les mêmes fichiers GGUF |
| llama.cpp | commit `5f837145d86ecc62333f3b83835c64275fdaa90e` | à compiler au même commit |
| Paramètres | prompt et template de `eval_gguf.py`, décodage greedy, 96 tokens au maximum | identiques (`phone_bench.py`) |
| Script | `phone_bench.py` (celui du bundle) | le même |

Ces 50 images sont celles de toutes les évals GGUF de la VM (sections 3 et 10 de
`results/README.md`). Avec le mmproj à 1024 px, SmolVLM Q8_0 y obtient 98 % sur la VM. La référence de ce
benchmark est un run de `phone_bench.py` sur la VM, avec le même bundle.

### Référence VM (02/12/2026)

Runs de `phone_bench.py` en mode `server`, 2 threads, sur le CPU de la VM, avec le bundle ci-dessous.
Ils sont dans `outputs/pixel_bundle/results/`, hors git. Médianes sur les 50 images :

| Modèle | Exact [IC 95 %] | Tronqués | Temps par image | dont prompt + image | Génération | Démarrage du serveur |
|---|---|---|---|---|---|---|
| Q4_K_M | 49/50 [89,5 ; 99,6] | 0 | 9,8 s | 9,3 s | 0,38 s (86 tokens/s) | 0,4 s |
| Q8_0 | 49/50 [89,5 ; 99,6] | 0 | 9,8 s | 9,3 s | 0,37 s (87 tokens/s) | 0,6 s |

- **Le mode serveur donne exactement les mêmes sorties que l'éval CLI de la VM**, sur les 50 images en
  Q8_0 (section 10 de `results/README.md`). Q4_K_M et Q8_0 donnent aussi les mêmes sorties sur les 50
  images. La seule erreur est un pion en trop, déjà connu.
- **Presque tout le temps vient de l'image :** environ 95 % du temps total. Le mmproj découpe chaque
  image en 4 tuiles et une vue globale, soit 352 tokens de prompt, et l'encodage prend environ 1,7 s par
  tuile sur 2 threads (mesuré en mode `cli`). Le chargement du modèle (moins de 1 s) et la génération
  (moins de 0,4 s) comptent peu.
- **Conséquence pour le téléphone :** quantiser le texte plus fort ne rendra pas SmolVLM plus rapide. Le
  levier, c'est le nombre de tuiles, par exemple une seule image de 512 px au lieu de 4 tuiles et d'une
  vue globale. Cela demanderait de réentraîner le modèle et de mesurer à nouveau la précision : **rien de
  cela n'est fait.**

## 1. Sur la VM : préparer le bundle (déjà fait le 02/12/2026)

```bash
cd ~/Projects/Image2FEN
scripts/pixel/make_pixel_bundle.sh --models q4_k_m q8_0   # crée outputs/pixel_bundle/, hors git
```

Le dossier contient les deux modèles, le mmproj, les 50 images, `manifest.jsonl`, `bundle_info.json`,
`smolvlm.jinja`, `phone_bench.py`, `run_on_phone.sh` et `SHA256SUMS`. Il fait 415 Mo, dont 125 Mo
pour Q4_K_M, 175 Mo pour Q8_0 et 104 Mo pour le mmproj. Sans Q8_0, il fait environ 240 Mo.

Pour récupérer le dossier sur le PC (ici avec `scp`, à adapter) :

```bash
scp -r <vm>:~/Projects/Image2FEN/outputs/pixel_bundle .
```

## 2. Sur le téléphone : installer Termux et compiler llama.cpp

1. Installer **Termux** depuis F-Droid ou depuis les versions GitHub du projet. Selon la doc de
   llama.cpp, la version du Play Store est encore expérimentale.
2. Dans Termux :

```sh
pkg update && pkg upgrade -y
pkg install -y git cmake clang python libandroid-spawn
termux-setup-storage            # accès à /sdcard (Téléchargements)
pkg install -y termux-api       # facultatif : batterie et température (application Termux:API requise)

git clone https://github.com/ggml-org/llama.cpp ~/llama.cpp
cd ~/llama.cpp
git checkout 5f837145d86ecc62333f3b83835c64275fdaa90e   # le commit de la VM
cmake -B build -DCMAKE_BUILD_TYPE=Release -DLLAMA_OPENSSL=OFF
cmake --build build --target llama-server llama-mtmd-cli -j 8
ls build/bin/llama-server build/bin/llama-mtmd-cli
```

`-DLLAMA_OPENSSL=OFF` évite une dépendance inutile ici. Sur la VM, la compilation garde `GGML_NATIVE=ON`
(le réglage par défaut) : sur le téléphone, CMake l'adapte au processeur du téléphone. Si la compilation
échoue, noter l'erreur et ne pas changer de commit sans le noter.

## 3. Copier le bundle

Par câble, depuis le PC (débogage USB activé) :

```sh
adb push pixel_bundle /sdcard/Download/pixel_bundle
```

Puis dans Termux, le copier dans le dossier personnel de Termux, plus rapide que `/sdcard` :

```sh
cp -r ~/storage/downloads/pixel_bundle ~/pixel_bundle
cd ~/pixel_bundle && sha256sum -c --quiet SHA256SUMS && echo "bundle OK"
```

## 4. Lancer les mesures

Conditions, identiques pour chaque run, à noter dans `--label` :

- **mode avion** et rien d'autre d'ouvert ;
- batterie **au-dessus de 80 %** ; noter si le téléphone est en charge (la charge chauffe le téléphone) ;
- téléphone **à température ambiante** ; attendre 5 min entre deux runs ;
- **écran allumé**, Termux au premier plan. Lancer `termux-wake-lock` avant les mesures et
  `termux-wake-unlock` après, sinon Android peut ralentir le processus.

```sh
cd ~/pixel_bundle
termux-wake-lock
sh run_on_phone.sh --model q4_k_m --threads 4 --n 3 --label "essai"            # vérification rapide
sh run_on_phone.sh --model q4_k_m --threads 4 --label "avion, 85 %, pas en charge"
sh run_on_phone.sh --model q8_0   --threads 4 --label "avion, 80 %, pas en charge"
sh run_on_phone.sh --model q4_k_m --threads 8 --label "avion, 75 %, pas en charge"   # facultatif
termux-wake-unlock
```

- **Mode `server` (par défaut) :** `llama-server` charge le modèle **une seule fois**. Le temps de
  démarrage est noté à part (`server_start_s`). Pour chaque image, on mesure le temps total vu par le
  client, le temps du prompt (image comprise), le nombre de tokens et la vitesse de génération.
- **Mode `cli` (`--mode cli`) :** une exécution de `llama-mtmd-cli` par image, comme `eval_gguf.py`. Le
  modèle est rechargé à chaque fois. On obtient le temps total et l'encodage de l'image, mais pas les
  autres temps : à cette version, `llama-mtmd-cli` ne les affiche pas.
- **Threads :** le Tensor G3 a 9 cœurs (1 très rapide, 4 rapides, 4 lents). `--threads 4` est un point de
  départ, `--threads 8` un essai. Garder le même réglage pour comparer deux runs.

Chaque run écrit `results/<date>_<modèle>_<mode>_t<threads>/`, avec `predictions.jsonl` (sortie brute
et temps de chaque image), `run_info.json` (réglages, modèle du téléphone, batterie et températures
quand Android les donne) et `llama.log`.

## 5. Rapatrier et comparer

Dans Termux :

```sh
cp -r ~/pixel_bundle/results ~/storage/downloads/pixel_results
```

Sur le PC :

```sh
adb pull /sdcard/Download/pixel_results .
scp -r pixel_results <vm>:~/Projects/Image2FEN/outputs/pixel_bundle/phone_results
```

Sur la VM :

```bash
cd ~/Projects/Image2FEN
python scripts/pixel/compare_phone_vm.py --bundle outputs/pixel_bundle \
    --vm outputs/pixel_bundle/results/<run VM q4_k_m> \
    --phone outputs/pixel_bundle/phone_results/<run téléphone q4_k_m>
```

Le script extrait le FEN avec le même code que l'éval VM. Il écrit pour chaque run un rapport
`python -m image2fen.eval --backend predictions` (`<run>/eval/report.md`). Il affiche ensuite un tableau
avec l'exact et son IC de Wilson, les sorties tronquées, la latence (médiane et p90), le temps du prompt
et la vitesse de génération. Il compte enfin les images où le téléphone et la VM donnent la même sortie,
avec un test de McNemar sur les images où un seul des deux a raison. Comparer un run du téléphone avec
le run VM **du même modèle**.

À n = 50, une image vaut 2 points : l'IC est large (voir la section 9 de `results/README.md`). Le test
apparié dira surtout si le téléphone donne les mêmes réponses que la VM. Avec le même GGUF et un décodage
greedy, c'est attendu, à quelques différences de calcul près.

## Depuis Windows (`adb.exe`, partage de connexion du téléphone)

Variante des étapes 3 à 5 quand le téléphone est branché sur un PC Windows plutôt que sur la VM. Utiliser
**`adb.exe` de Windows**, pas `adb` dans WSL : sous WSL, il ne voit ni l'USB ni le réseau local.
`<vm>` désigne l'hôte SSH de la VM, `<numéro_de_série>` celui du téléphone (`adb.exe devices`) et `<ip>`
l'adresse utilisée par `adb.exe connect`.

1. **Copier le bundle sur le PC, avant de passer sur le partage de connexion du téléphone.** Une fois le PC
   connecté au téléphone, il peut ne plus atteindre la VM. Dans PowerShell :

   ```powershell
   scp -r <vm>:~/Projects/Image2FEN/outputs/pixel_bundle .
   ```

2. **Passer adb en Wi-Fi** (procédure déjà validée) :

   ```powershell
   adb.exe -s <numéro_de_série> tcpip 5555   # téléphone branché en USB, une fois
   # débrancher le câble, activer le partage de connexion du téléphone, y connecter le PC
   adb.exe connect <passerelle IPv4 du PC>:5555   # accepter la clé RSA sur le téléphone
   ```

3. **Copier le bundle sur le téléphone**, puis le placer dans le dossier personnel de Termux :

   ```powershell
   adb.exe -s <ip>:5555 push pixel_bundle /sdcard/Download/pixel_bundle
   ```

   ```sh
   # dans Termux
   termux-setup-storage
   cp -r ~/storage/downloads/pixel_bundle ~/pixel_bundle
   cd ~/pixel_bundle && sha256sum -c --quiet SHA256SUMS && echo "bundle OK"
   ```

4. **Facultatif : taper les commandes depuis le PC** avec le serveur SSH de Termux (port 8022) :

   ```sh
   # dans Termux, une fois
   pkg install -y openssh
   passwd          # mot de passe du compte Termux
   sshd            # démarre le serveur sur le port 8022
   whoami          # nom d'utilisateur à donner à ssh
   ```

   ```powershell
   ssh -p 8022 <utilisateur>@<ip>
   ```

5. **Lancer les mesures sans connexion.** Le mode avion coupe aussi le partage de connexion, donc la
   session SSH ou adb. Lancer en arrière-plan, puis couper :

   ```sh
   cd ~/pixel_bundle
   termux-wake-lock
   nohup sh run_on_phone.sh --model q4_k_m --threads 4 --label "avion, 85 %, câble débranché" > bench_q4.log 2>&1 &
   ```

   Activer ensuite le mode avion pendant la mesure, environ 10 min par modèle si le téléphone va aussi
   vite que la VM. Désactiver le mode avion et se reconnecter pour suivre l'avancement
   (`tail bench_q4.log`), puis lancer Q8_0 de la même façon. **Noter dans `--label` si le câble USB est
   branché** : la charge chauffe le téléphone et peut changer les temps. `termux-wake-unlock` à la fin.

6. **Rapatrier les résultats.** Dans Termux : `cp -r ~/pixel_bundle/results ~/storage/downloads/pixel_results`.
   Sur le PC, toujours connecté au partage de connexion du téléphone :

   ```powershell
   adb.exe -s <ip>:5555 pull /sdcard/Download/pixel_results .
   ```

   Puis, de retour sur un réseau qui atteint la VM :

   ```powershell
   scp -r pixel_results <vm>:~/Projects/Image2FEN/outputs/pixel_bundle/phone_results
   ```

   Sur la VM, lancer `compare_phone_vm.py` comme à l'étape 5.

7. **Refermer le mode Wi-Fi d'adb** (le port 5555 reste ouvert sinon) :

   ```powershell
   adb.exe -s <ip>:5555 usb
   ```

   Arrêter aussi `sshd` dans Termux s'il a servi (`pkill sshd`).

## 6. Suite possible : le CNN 64 cases sur le téléphone

Le CNN de la section 11 (1,17 Mo, environ 52 ms par image sur 2 threads de la VM) serait bien plus léger.
Il faudrait l'exporter en ONNX ou en TFLite sur la VM, puis écrire un petit script pour le téléphone.
**Pas fait :** il faut vérifier qu'un runtime (onnxruntime ou TFLite) s'installe dans Termux sur ce
téléphone. Ses résultats ne seraient pas comparables à ceux du VLM sur des images non recadrées.
