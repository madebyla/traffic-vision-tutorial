# #8 : Démo finale

Objectif : **une seule commande**, lancée depuis le terminal SSH, qui part du modèle champion de MLflow et produit une vidéo de démonstration : l'extrait brut à gauche, la vidéo annotée par DeepStream à droite, avec un titre.

```
bash scripts/demo/demo.sh /work/clips/<extrait>.mp4
   1. train      prepare_onnx.py    champion MLflow + softmax  -> /work/models/deepstream/vehicle_classifier.onnx
   2. train      make_config.py     config de cet extrait      -> /work/demo/<extrait>/app.txt
   3. deepstream deepstream-app     détecteur, suivi, classifieur -> /work/demo/<extrait>/annotated.mp4
   4. train      side_by_side.py    brut | annoté + titre      -> /work/demo/<extrait>/demo.mp4
```

| Fichier | Rôle |
|---|---|
| [src/trafic/deepstream.py](../../src/trafic/deepstream.py) | `set_option` : changer une clé d'une section de config (exercice 1) |
| [tests/test_deepstream.py](../../tests/test_deepstream.py) | ses tests (fournis) |
| [make_config.py](make_config.py) | écrit la config de la démo à partir de `configs/deepstream/app.txt` (fourni) |
| [side_by_side.py](side_by_side.py) | la commande FFmpeg de la vidéo finale (exercice 2) |
| [demo.sh](demo.sh) | enchaîne les 4 étapes (exercice 3) |

Vérifier d'abord que le FFmpeg du conteneur `train` a les filtres utilisés (Dev Container) :

```bash
ffmpeg -hide_banner -filters | grep -E " (hstack|drawtext|scale) "
```

Attendu : 3 lignes. S'il manque `drawtext`, le dire avant l'exercice 2 (le titre se fera autrement).

### Pannes possibles

| Symptôme | Cause | Remède |
|---|---|---|
| `git pull` refusé : `Your local changes ... would be overwritten` | le même fichier a été modifié sur le PC et sur le serveur | modifier un fichier d'un seul côté ; si la version locale ne compte pas, `git restore <fichier>` puis `git pull` |
| `git push` refusé : `fetch first` | l'autre machine a poussé entre-temps | `git pull --rebase`, puis `git push` |
| le Dev Container se déconnecte pendant `demo.sh` | `docker compose up` a recréé `train` | `--no-recreate` (déjà dans le script) ; *Reload Window* |
| `cudaErrorNoDevice`, `Failed to initialize NVML` | un conteneur a perdu les GPU | `docker compose --profile deepstream up -d --force-recreate deepstream` (ou `train`), à la main |

---

## 1. Modifier une config deepstream-app

### Le principe

Au #7, chaque essai demandait de modifier `app.txt` à la main (`uri`, `output-file`, `type`, `file-loop`...), avec le risque d'oublier une ligne. Pour la démo, un script part de `app.txt` et ne change que ce qu'il faut, dans une **copie** (`/work/demo/<extrait>/app.txt`) : `app.txt` reste intact.

La difficulté : la même clé existe dans plusieurs sections (`enable`, `gpu-id`, `type`...). Il faut lire le texte ligne par ligne en retenant **la section en cours**.

### Exemple jouet

Lire un texte à sections, ligne par ligne, en retenant la section en cours. À coller dans `python` :

```python
text = """[chat]
nom=Tom
age=3

[chien]
nom=Rex
age=5
"""

current = None
for i, line in enumerate(text.splitlines()):
    if line.startswith("[") and line.endswith("]"):
        current = line[1:-1]
    print(i, repr(current), repr(line))
```

Attendu : chaque ligne avec le nom de sa section (`None` avant la première). `nom=` apparaît deux fois, dans deux sections différentes.

### À faire

Complète `set_option` dans [src/trafic/deepstream.py](../../src/trafic/deepstream.py) (Dev Container) :

```bash
pytest -v tests/test_deepstream.py
```

Résultat attendu : `3 passed`. Puis, sur un vrai extrait :

```bash
python scripts/demo/make_config.py /work/clips/d470e9eb-4ea28e96.mp4
```

```bash
diff configs/deepstream/app.txt /work/demo/d470e9eb-4ea28e96/app.txt
```

`diff` affiche les lignes qui diffèrent entre deux fichiers (`<` : le 1er, `>` : le 2e). Attendu : seulement `uri`, `output-file`, et éventuellement `type`, `file-loop` et les `enable` s'ils n'avaient pas déjà la bonne valeur.

**Questions :**
- (+) Pourquoi lever `KeyError` quand la clé n'existe pas, plutôt que l'ajouter ou ne rien faire ? (Souviens-toi de `hieght` au #7.)
- Pourquoi écrire la config de la démo dans `/work/demo/...` et pas dans le dépôt ?

---

## 2. La vidéo de démonstration avec FFmpeg

### Le principe

Au #1, chaque commande FFmpeg avait une entrée et des filtres simples (`-vf scale=...`). Pour assembler **deux** vidéos, il faut `-filter_complex` : les entrées s'appellent `[0:v]` (la vidéo de la 1re entrée), `[1:v]` (la 2e), et les filtres s'enchaînent avec des virgules.

| Filtre | Rôle |
|---|---|
| `hstack=inputs=2` | met les vidéos côte à côte (même hauteur exigée) ; `vstack` : l'une sous l'autre ; `xstack` : la mosaïque du #1 |
| `scale=1920:-2` | largeur 1920, hauteur calculée pour garder les proportions (`-2` : paire, exigé par H.264) |
| `drawtext=text='...':x=...:y=...` | écrit un texte ; `w` et `text_w` = largeur de l'image et du texte, d'où `x=(w-text_w)/2` pour centrer |

### Exemple jouet

Deux mires de test de 3 s, côte à côte, avec un titre (Dev Container) :

```bash
ffmpeg -y -f lavfi -i testsrc=size=320x240:duration=3 -f lavfi -i smptebars=size=320x240:duration=3 \
  -filter_complex "[0:v][1:v]hstack=inputs=2,drawtext=text='Deux mires':x=(w-text_w)/2:y=10:fontsize=24:fontcolor=white:box=1:boxcolor=black@0.5" \
  /work/demo/jouet.mp4
```

`-f lavfi -i testsrc=...` fabrique une vidéo de test sans fichier (comme `videotestsrc` au #7) ; `testsrc` dessine lui-même un compteur, pour voir que la vidéo défile sans saut. `-f lavfi` ne sert qu'à ces sources fabriquées, jamais devant un vrai fichier. Pour voir la vidéo : dans VS Code, dossier `/work` (*File -> Add Folder to Workspace...*), clic droit sur `demo/jouet.mp4` -> *Download* (un fichier dans `/tmp` du conteneur n'apparaît pas dans l'explorateur). Attendu : deux mires côte à côte, un titre en haut.

Dans un script Python, la même commande est une **liste** (comme au #1) : chaque argument est un élément, et le filtre entier est **un seul** élément, sans les guillemets du terminal (ils ne servaient qu'au shell). Pour couper une longue chaîne sur plusieurs lignes, Python colle deux chaînes qui se suivent **sans virgule** :

```python
args = ["a", "b"
        "c", "d"]
print(args)   # ['a', 'bc', 'd'] : "b" et "c" sont collés, il n'y a que 3 éléments
```

### À faire

Complète `build_command` dans [side_by_side.py](side_by_side.py). Il faut d'abord une vidéo annotée : lance DeepStream sur la config de l'exercice 1 (terminal SSH) :

```bash
docker compose exec deepstream deepstream-app -c /work/demo/d470e9eb-4ea28e96/app.txt
```

Puis (Dev Container) :

```bash
python scripts/demo/side_by_side.py /work/clips/d470e9eb-4ea28e96.mp4
```

Résultat attendu : `Écrit : /work/demo/d470e9eb-4ea28e96/demo.mp4`, une vidéo de 1920 x 540 (vérifie avec `ffprobe`, comme au #1), brut à gauche, annoté à droite, le titre en haut.

**Questions :**
- (+) Pourquoi `hstack` exige-t-il deux vidéos de même hauteur ? Que faudrait-il ajouter si l'une était en 1920 x 1080 ?
- Les deux vidéos ont-elles exactement le même nombre d'images ? Que fait `hstack` si l'une est plus courte ? (Option `shortest`.)

---

## 3. La démo en une commande

### Le principe

Les étapes tournent dans deux conteneurs différents : Python dans `train`, `deepstream-app` dans `deepstream`. Un script **bash**, lancé sur le serveur, les enchaîne avec `docker compose exec`.

| Élément de bash | Rôle |
|---|---|
| `set -euo pipefail` | s'arrêter à la 1re erreur, au lieu de continuer avec des fichiers absents |
| `$1`, `${1:?message}` | le 1er argument du script ; arrêt avec le message s'il manque |
| `NAME=$(commande)` | le résultat d'une commande dans une variable (pas d'espace autour du `=`) |
| `"$VAR"` | toujours entre guillemets : un chemin avec un espace resterait un seul argument |
| `docker compose exec -T` | lance une commande dans un conteneur, **sans terminal interactif** (obligatoire dans un script) |
| `docker compose up -d --no-recreate` | démarre un conteneur s'il ne tourne pas, sans toucher à celui qui existe (sans l'option, `up` recrée `train` et coupe le Dev Container) |

### Exemple jouet

Un script de 4 lignes, sur le serveur. La 1re commande **écrit** le script : tout ce qui est entre `<<'EOF'` et `EOF` part dans `/tmp/jouet.sh`. Colle-la telle quelle dans le terminal ; ce n'est pas le contenu du script (copiée dans un fichier `.sh`, elle ne ferait que réécrire `/tmp/jouet.sh`, en silence).

```bash
cat > /tmp/jouet.sh <<'EOF'
set -euo pipefail
NOM=${1:?"usage : bash /tmp/jouet.sh <nom>"}
echo "Bonjour $NOM, le conteneur train dit :"
docker compose exec -T train python -c "print('bonjour depuis', __import__('socket').gethostname())"
EOF
```

```bash
bash /tmp/jouet.sh toi; bash /tmp/jouet.sh
```

Attendu : le message, puis le nom du conteneur ; puis, sans argument, `usage : ...` et l'arrêt. (À lancer depuis le dossier du dépôt : `docker compose` y cherche `docker-compose.yml`.)

### À faire

Complète les 4 étapes de [demo.sh](demo.sh) (et retire les deux lignes `echo "TODO..."` et `exit 1`). Puis, dans le terminal SSH, dossier du dépôt, sur un **autre** extrait. Le script tourne sur le serveur, mais le chemin à donner est celui **vu des conteneurs** (`/work/clips/...`, pas `~/trafic_work/clips/...`) : le script le vérifie.

```bash
bash scripts/demo/demo.sh /work/clips/<un autre extrait>.mp4
```

Résultat attendu : les sorties des 4 étapes, puis `Démo prête : /work/demo/<extrait>/demo.mp4`. Le moteur TensorRT est en cache (#7) : moins d'une minute en tout.

Pour vérifier l'arrêt sur erreur : `bash scripts/demo/demo.sh /work/clips/nexiste_pas.mp4` doit s'arrêter à l'étape 2, avec `Extrait introuvable`.

**Questions :**
- (+) `prepare_onnx.py` réécrit l'ONNX à chaque démo, mais `sgie_vehicles.txt` donne `model-engine-file`. Que se passe-t-il si quelqu'un déplace l'alias `champion` sur une autre version dans MLflow ? Comment s'en protéger ?
- Pourquoi `-T` ? Que se passe-t-il sans, quand le script est lancé par une tâche planifiée (`cron`) ?

---

## 4. README final

Dans [README.md](../../README.md) (sur le PC, en fin de chapitre) : la commande de la démo dans le tableau des commandes, et la section " J5 : Assemblage ". Optionnel : une image de la démo (une image extraite avec FFmpeg, comme au #1).

---

## Bonus

- **La démo en mosaïque** : la même chose avec `configs/deepstream/app_4flux.txt` (le multi-flux du #7), 4 extraits d'un coup.
- **Un GIF pour le README** : `ffmpeg -i demo.mp4 -vf "fps=10,scale=640:-1" -t 5 demo.gif` (un GIF n'a que 256 couleurs : court et petit).
