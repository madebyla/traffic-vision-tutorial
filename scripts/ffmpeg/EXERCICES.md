# #1 : FFmpeg

Tout se fait dans le terminal du Dev Container. Écris tes commandes à la place des `TODO`, puis réponds aux questions sous chaque exercice.

Les sorties vont dans `/work/ffmpeg` (hors du dépôt) :

```bash
mkdir -p /work/ffmpeg
ls /datasets/bdd100k/videos/test | head -20     # choisis une vidéo
VIDEO=/datasets/bdd100k/videos/test/<nom_de_la_video>
```

`$VIDEO` disparaît quand tu fermes le terminal : note la ligne quelque part pour la recopier.

Pour regarder un résultat dans VS Code : `code /work/ffmpeg/<fichier>`. Pour une vidéo, clic droit sur le fichier dans l'explorateur -> *Download* et ouvre-la sur le PC. Pour voir `/work` dans l'explorateur : *File -> Add Folder to Workspace...* -> `/work`.

Documentation : `ffmpeg -h filter=<nom>` dans le terminal, ou https://ffmpeg.org/ffmpeg-filters.html sur le PC.

Structure de toute commande : `ffmpeg [options de l'entrée] -i entrée [options de la sortie] sortie`. La position d'une option compte.

---

## 1. Lire les informations d'une vidéo (`ffprobe`)

a) Affiche toutes les informations de `$VIDEO`.

```bash
# TODO
```

b) N'affiche que le codec, la résolution, les images par seconde et la durée du flux vidéo, sur une ligne.
Indices : `-v error`, `-select_streams v:0`, `-show_entries stream=...`, `-of csv=p=0`.
Pour trouver le nom exact d'un champ : `ffprobe -v error -select_streams v:0 -show_streams $VIDEO` affiche tous les champs, `| grep -i <mot>` pour chercher.

```bash
# TODO
```

**Questions :**
- Quel codec, quelle résolution, combien d'images par seconde, quelle durée ? Y a-t-il un flux audio ?
- Dans quel ordre s'affichent les colonnes ? Est-ce celui que tu as demandé ?
- Il n'y a pas de champ `fps` : compare `r_frame_rate` et `avg_frame_rate`. Sont-ils égaux ? Qu'est-ce que ça dit de la vidéo ?
- Regarde la largeur et la hauteur, puis extrais une image pour la regarder. Qu'est-ce qui ne colle pas ? Où se cache l'explication ?
- Bonus : affiche l'instant de chaque image (`-show_entries packet=pts_time`). Pourquoi ne sont-ils pas dans l'ordre ?

---

## 2. Découper un extrait

Garde 10 secondes à partir de la 5e seconde, de deux façons :

a) sans réencoder (`-c copy`) -> `/work/ffmpeg/extrait_copy.mp4`

```bash
# TODO
```

b) en réencodant (`-c:v libx264`) -> `/work/ffmpeg/extrait_x264.mp4`

```bash
# TODO
```

Indices : `-ss`, `-t`. Mets `time` devant la commande pour mesurer sa durée. FFmpeg ne crée pas les dossiers de sortie.

**Questions :**
- Laquelle est la plus rapide ?
- Vérifie la durée des deux fichiers avec `ffprobe` : pourquoi la version `-c copy` ne commence-t-elle pas forcément pile à 5 s ? (cherche " keyframe " / image clé)
- Compare la résolution et la rotation des deux extraits. Pourquoi sont-elles différentes ?
- Combien d'images par seconde dans l'extrait réencodé ? Regarde aussi la dernière ligne affichée par `ffmpeg` (`frame=`, `dup=`, `drop=`). Que s'est-il passé, et comment l'éviter ?

---

## 3. Redimensionner

Réduis la vidéo en 640 pixels de large, en gardant les proportions -> `/work/ffmpeg/petit.mp4`.
Indice : le filtre `scale` (`-vf scale=...`), et ce que veut dire `-2` comme hauteur.

```bash
# TODO
```

**Questions :**
- Pourquoi `-2` plutôt que `-1` ? (essaie avec 500 de large au lieu de 640)
- Que devient la taille du fichier (`ls -lh`) ? Est-elle proportionnelle au nombre de pixels ?

---

## 4. Extraire des images

À partir de `$VIDEO`.

a) Une image par seconde, en JPG -> `/work/ffmpeg/images/img_%03d.jpg`.
Indice : le filtre `fps`.

```bash
mkdir -p /work/ffmpeg/images
# TODO
```

b) Une seule image, à 12 secondes exactement -> `/work/ffmpeg/image_12s.jpg`.
Indice : `-frames:v 1`.

```bash
# TODO
```

**Questions :**
- Combien d'images en a) ? (`ls ... | wc -l`)
- À quoi sert `%03d` ?
- Que change l'option `-q:v` ? (compare 2 et 31)
- En b), mesure avec `time` les deux placements de `-ss` (avant et après `-i`). Lis les trois lignes `real`, `user`, `sys` : laquelle montre vraiment le travail fait ? Mesure plusieurs fois.

---

## 5. Mosaïque de 4 vidéos (`xstack`)

Assemble 4 vidéos en une grille 2 x 2, en 1280 x 720 au total -> `/work/ffmpeg/mosaique.mp4`.
Indices : 4 fois `-i`, `-filter_complex`, réduire chaque vidéo de moitié avec `scale`, puis `xstack=inputs=4:layout=0_0|w0_0|0_h0|w0_h0`. Ajoute `-t 10` pour ne garder que 10 secondes.

Syntaxe de `-filter_complex` : `[entrée]filtre=paramètres[étiquette]`, `;` entre deux chaînes. Mets tout le filtre entre guillemets.

```bash
# TODO
```

Ouvre le résultat dans VLC. S'il ne ressemble pas à ce que tu attends, regarde la dernière ligne affichée par `ffmpeg` : combien d'images (`frame=`) pour 10 secondes ? D'où vient ce nombre ?

**Questions :** que veulent dire `[0:v]`, `[a]`, `w0`, `h0` ? Pourquoi faut-il `-filter_complex` et pas `-vf` ?

---

## 6. Utiliser le GPU

Sur la vidéo entière, à cadence fixe, mesuré deux fois.

a) Réencode `$VIDEO` avec l'encodeur GPU `h264_nvenc` -> `/work/ffmpeg/nvenc.mp4`, et compare le temps avec `libx264`.

```bash
# TODO
```

b) Ajoute le décodage sur GPU (`-hwaccel cuda` avant `-i`).

```bash
# TODO
```

**Questions :**
- Quel est le gain de temps (`real`) ? Et le gain de calcul processeur (`user`) ? Lequel compte le plus sur une machine partagée ?
- Pendant l'encodage, lance `nvidia-smi dmon` sur le serveur. Que montrent les colonnes `enc`, `dec` et `sm` ? Pourquoi le décodage sur GPU ne fait-il pas gagner de temps ?

---

## Ensuite

- `prepare_clips.py` : prépare les extraits pour DeepStream.
- `benchmark.py` : mesure GPU contre CPU et remplit le tableau comparatif.

Avant de croire les chiffres du benchmark, vérifie ta mesure de qualité sur un cas dont tu connais la réponse.
