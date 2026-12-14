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
**- (+) Pourquoi lever `KeyError` quand la clé n'existe pas, plutôt que l'ajouter ou ne rien faire ? (Souviens-toi de `hieght` au #7.)**

Les deux autres choix rendraient une faute de frappe silencieuse : ne rien faire laisse l'ancienne valeur
  (la démo tourne avec un mauvais réglage, sans message) ; ajouter la clé écrit `hieght=720`, que DeepStream ignore
  à son tour (un simple `WARN` dans le log, comme au #7). Avec `KeyError`, le script s'arrête tout de suite et dit
  quelle clé de quelle section manque.

**- Pourquoi écrire la config de la démo dans `/work/demo/...` et pas dans le dépôt ?**

 C'est un fichier **produit**, pas écrit à la main : un par extrait, réécrit à chaque démo, à partir de
  `configs/deepstream/app.txt` (qui, lui, est dans le dépôt). Il pointe vers des fichiers de `/work` (l'extrait,
  la vidéo annotée) qui ne sont pas dans Git et n'existent que sur ce serveur : versionné, il ne servirait à
  personne et encombrerait `git status`. Même règle que pour les modèles et les vidéos : le code dans le dépôt,
  les sorties dans `/work`.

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
  /tmp/jouet.mp4
```

`-f lavfi -i testsrc=...` fabrique une vidéo de test sans fichier (comme `videotestsrc` au #7). Ouvre `/tmp/jouet.mp4` : deux mires côte à côte, un titre en haut.

Dans un script Python, la même commande est une **liste** (comme au #1) : chaque argument est un élément, et le filtre entier est **un seul** élément, sans les guillemets du terminal (ils ne servaient qu'au shell).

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
**- (+) Pourquoi `hstack` exige-t-il deux vidéos de même hauteur ? Que faudrait-il ajouter si l'une était en 1920 x 1080 ?**

 `hstack` produit une seule image rectangulaire : les deux vidéos doivent avoir le même nombre de lignes pour être
  posées côte à côte, et il ne redimensionne rien lui-même. Avec une vidéo en 1920 x 1080, la ramener d'abord à la
  hauteur de l'autre : `[1:v]scale=-2:720[b];[0:v][b]hstack=inputs=2` (`[b]` nomme la sortie de `scale`, `;` sépare
  deux chaînes de filtres). Autre solution : ajouter des bandes à la plus petite (`pad`).

**- Les deux vidéos ont-elles exactement le même nombre d'images ? Que fait `hstack` si l'une est plus courte ? (Option `shortest`.)**

Oui ici : DeepStream rend une image annotée par image reçue (vérifié avec `ffprobe -count_frames` : ... images
  chacune). Si l'une était plus courte, `hstack` garderait sa dernière image figée jusqu'à la fin de l'autre ;
  avec `shortest=1`, la vidéo finale s'arrête à la fin de la plus courte.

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

### Exemple jouet

Un script de 4 lignes (sur le serveur) :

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

Complète les 4 étapes de [demo.sh](demo.sh) (et retire les deux lignes `echo "TODO..."` et `exit 1`). Puis, dans le terminal SSH, dossier du dépôt, sur un **autre** extrait :

```bash
bash scripts/demo/demo.sh /work/clips/<un autre extrait>.mp4
```

Résultat attendu : les sorties des 4 étapes, puis `Démo prête : /work/demo/<extrait>/demo.mp4`. Le moteur TensorRT est en cache (#7) : moins d'une minute en tout.

Pour vérifier l'arrêt sur erreur : `bash scripts/demo/demo.sh /work/clips/nexiste_pas.mp4` doit s'arrêter à l'étape 2, avec `Extrait introuvable`.

**Questions :**
- **(+) `prepare_onnx.py` réécrit l'ONNX à chaque démo, mais `sgie_vehicles.txt` donne `model-engine-file`. Que se passe-t-il si quelqu'un déplace l'alias `champion` sur une autre version dans MLflow ? Comment s'en protéger ?**

  `prepare_onnx.py` écrit bien le nouvel ONNX, mais `nvinfer` charge directement le moteur donné par
  `model-engine-file` s'il existe, **sans vérifier** qu'il a été construit à partir de cet ONNX (le log dit
  `deserialized trt engine`, aucune reconstruction). C'est donc **l'ancien modèle** qui tourne, sans aucun message :
  une erreur silencieuse.
  Pour s'en protéger, relier le moteur à la version du modèle :
  - ranger l'ONNX et son moteur dans un dossier par version (`/work/models/deepstream/v<version>/`), et générer la
    config du classifieur avec ce chemin (`set_option` sur `onnx-file` et `model-engine-file`) : une nouvelle
    version n'a pas encore de moteur, il est construit au 1er lancement ;
  - ou supprimer le moteur quand la version du champion change (`prepare_onnx.py` connaît la version).
  Retirer `model-engine-file` marcherait aussi, mais reconstruirait le moteur à chaque démo (~ 30 s).

**- Pourquoi `-T` ? Que se passe-t-il sans, quand le script est lancé par une tâche planifiée (`cron`) ?**

 Par défaut, `docker compose exec` réclame un terminal (TTY), pour qu'on puisse taper dans le conteneur. Une tâche
  planifiée n'a pas de terminal : la commande échoue avec `the input device is not a TTY`, et le script s'arrête
  (`set -e`). `-T` lance la commande sans terminal : elle marche à la main comme en tâche planifiée. Un terminal
  modifie aussi la sortie (couleurs, retours chariot `\r`), ce qui pollue les logs.

---

## Bonus

- **La démo en mosaïque** : la même chose avec `configs/deepstream/app_4flux.txt` (le multi-flux du #7), 4 extraits d'un coup.
- **Un GIF pour le README** : `ffmpeg -i demo.mp4 -vf "fps=10,scale=640:-1" -t 5 demo.gif` (un GIF n'a que 256 couleurs : court et petit).
