# #1 : FFmpeg

Tout se fait dans le terminal du Dev Container. Écris tes commandes à la place des `TODO`, puis réponds aux questions sous chaque exercice.

Les sorties vont dans `/work/ffmpeg` (hors du dépôt) :

```bash
mkdir -p /work/ffmpeg
VIDEO=/datasets/bdd100k/videos/test/<nom_de_la_video>
```

Documentation : `ffmpeg -h filter=<nom>` dans le terminal, ou https://ffmpeg.org/ffmpeg-filters.html sur le PC.

---

## 1. Lire les informations d'une vidéo (`ffprobe`)

a) Affiche toutes les informations de `$VIDEO`.

```bash
ffprobe $VIDEO
```

b) N'affiche que le codec, la résolution, les images par seconde et la durée du flux vidéo, sur une ligne.

```bash
# Sur une ligne (ordre des colonnes imposé par ffprobe : codec, largeur, hauteur, cadence, durée)
ffprobe -v error -select_streams v:0 -show_entries stream=codec_name,width,height,avg_frame_rate,duration -of csv=p=0 $VIDEO
# -> h264,720,1280,181200/6017,40.113333

# Avec le nom de chaque valeur (plus lisible)
ffprobe -v error -select_streams v:0 -show_entries stream=codec_name,width,height,avg_frame_rate,duration -of default=nw=1 $VIDEO

# La rotation (rangée dans des sous-sections, pas dans les champs du flux)
ffprobe -v error -select_streams v:0 -show_streams $VIDEO | grep -i -E "rotat|width|height"
# -> TAG:rotate=270 et rotation=90

# Tous les flux du fichier
ffprobe -v error -show_entries stream=index,codec_type -of default=nw=1 $VIDEO
# -> un seul flux : index=0, codec_type=video
```

**Réponses :**
- **Codec :** H.264, avec des images B (ordre de décodage != ordre d'affichage).
- **Résolution :** stockée en 720 x 1280 (portrait), avec une rotation de 90 degres -> affichée en 1280 x 720 (paysage). `ffmpeg` applique la rotation tout seul ; DeepStream non.
- **Images par seconde :** ~ 30,1 en moyenne (`avg_frame_rate` = 181200/6017, soit 1 208 images en 40,11 s). Cadence irrégulière : `r_frame_rate` = 59,94, car la vidéo vient d'un téléphone. On forcera 30 i/s pour les extraits.
- **Durée :** 40,1 s.
- **Audio :** aucun.

---

## 2. Découper un extrait

Garde 10 secondes à partir de la 5e seconde, de deux façons :

a) sans réencoder (`-c copy`) -> `/work/ffmpeg/extrait_copy.mp4`

```bash
time ffmpeg -ss 5 -i $VIDEO -t 10 -c copy /work/ffmpeg/extrait_copy.mp4
```
Attention à l'order des commandes : ffmpeg -ss 5 -t 10 -c copy -i $VIDEO /work/ffmeg/extrait_copy.mp4 ne marche pas. 

b) en réencodant (`-c:v libx264`) -> `/work/ffmpeg/extrait_x264.mp4`

```bash
time ffmpeg -ss 5 -i $VIDEO -t 10 -c:v libx264 /work/ffmpeg/extrait_x264.mp4
```

**À retenir sur la commande :**
- Structure : `ffmpeg [options entrée] -i entrée [options sortie] sortie`.
- `-c copy` avant `-i` -> `Unknown decoder 'copy'` : placé avant `-i`, `-c` désigne le décodeur de l'entrée.
- `-ss` avant `-i` : saut rapide au point de départ. Après `-i` : tout est décodé depuis le début (précis mais lent).
- FFmpeg ne crée pas les dossiers de sortie (`mkdir -p` avant).


**Questions :** laquelle est la plus rapide ? Vérifie la durée des deux fichiers avec `ffprobe` : pourquoi la version `-c copy` ne commence-t-elle pas forcément pile à 5 s ? (cherche " keyframe " / image clé)


| | `-c copy` | `-c:v libx264` |
|---|---|---|
| Temps (`real`) | ... s | ... s |
| Durée de l'extrait | 10,06 s | 10,01 s |
| Résolution stockée | 720 x 1280 + rotation 270 | 1280 x 720, plus de rotation |
| Images par seconde | 30 | 59,94 (images dupliquées) |

- **La plus rapide :** `-c copy`, car rien n'est décodé ni réencodé : FFmpeg recopie les données.
- **Pourquoi `-c copy` ne coupe pas pile à 5 s :** sans décodage, FFmpeg ne peut commencer que sur une **image clé** (image I, une image complète). Les images P et B ne contiennent que des différences avec d'autres images : sans l'image I qui les précède, elles sont illisibles. L'extrait démarre donc sur l'image I la plus proche de 5 s. En réencodant, FFmpeg reconstruit les images depuis l'image I précédente et coupe pile où on veut.
- **Rotation automatique (*autorotate*)** : ce n'est pas `libx264` qui tourne l'image, c'est le décodage. Dès que FFmpeg décode une vidéo, il lit l'indication de rotation et tourne les images juste après le décodage (activé par défaut). L'encodeur, quel qu'il soit (`libx264`, `h264_nvenc`...), reçoit des images déjà en paysage, et la sortie n'a plus d'indication de rotation. Avec `-c copy`, rien n'est décodé : les pixels restent en portrait avec `rotate=270`. Pour désactiver la rotation : `-noautorotate`, avant `-i` (c'est une option de l'entrée).

```
-c:v libx264 :  décodage -> rotation auto -> encodage    -> 1280x720, pas de rotation
-c copy      :  (rien de décodé, données recopiées)    -> 720x1280 + rotate=270
```
- **Le piège des 59,94 fps :** en réencodant vers du MP4, FFmpeg impose une cadence constante, prise sur `r_frame_rate` (59,94), et duplique des images pour combler les trous (`dup=` dans la dernière ligne de `ffmpeg`). Solution : forcer la cadence avec `-r 30` après `-i`.
---

## 3. Redimensionner

Réduis la vidéo en 640 pixels de large, en gardant les proportions -> `/work/ffmpeg/petit.mp4`.
Indice : le filtre `scale` (`-vf scale=...`), et ce que veut dire `-2` comme hauteur.

```bash
ffmpeg -i /work/ffmpeg/extrait_x264.mp4 -vf scale=640:-2 /work/ffmpeg/petit.mp4
```
**À retenir sur la commande :**
- `scale` est un **filtre** : il se passe avec `-vf` (*video filter*) -> `-vf scale=LARGEUR:HAUTEUR`.
- `-v` n'est pas " vidéo " mais le niveau de messages (`-v error`).
- `iw` / `ih` = largeur / hauteur d'entrée (ex. `scale=iw/2:ih/2` pour diviser par 2).
- Une dimension à `-1` ou `-2` = FFmpeg la calcule pour garder les proportions.

**Questions :** pourquoi `-2` plutôt que `-1` ? Que devient la taille du fichier ?
- **Pourquoi `-2` plutôt que `-1` :** `-1` arrondit la hauteur calculée au plus proche, `-2` au nombre **pair** le plus proche. H.264 (`yuv420p`) stocke une seule couleur par bloc de 2 x 2 pixels, donc il exige des dimensions paires. Avec 500 de large : `-1` -> 281 -> erreur `height not divisible by 2` ; `-2` -> 282 -> OK. Avec 640, les deux donnent 360 (déjà pair).
- **Taille du fichier :** 4.6 Mo -> 1.4 Mo. Environ 3 fois moins de pixels (640 x 360 contre 1280 x 720), donc un fichier beaucoup plus léger.

Commande pour avoir les infos du fichier (taille, durée, débit)
```bash
ffprobe -v error -show_entries format -of default=nw=1 /work/ffmpeg/petit.mp4
```

---

## 4. Extraire des images

a) Une image par seconde, en JPG -> `/work/ffmpeg/images/img_%03d.jpg`.
Indice : le filtre `fps`.

```bash
mkdir -p /work/ffmpeg/images
ffmpeg -i $VIDEO -vf fps=1 -q:v 2 /work/ffmpeg/images/img_%03d.jpg
```

b) Une seule image, à 12 secondes exactement -> `/work/ffmpeg/image_12s.jpg`.
Indice : `-frames:v 1`.

```bash
ffmpeg -ss 12 -i $VIDEO -frames:v 1 /work/ffmpeg/images_12s.jpg
```

**Questions :** combien d'images en a) ? À quoi sert `%03d` ? Que change l'option `-q:v` ?


- **Nombre d'images :** 40 (vidéo de 40 s x 1 image par seconde). (```ls /work/ffmpeg/images | wc -l```)
- **`%03d` :** un numéro entier (`d`), écrit sur 3 chiffres (`3`), complété par des zéros à gauche (`0`) -> `img_001.jpg`, `img_002.jpg`... Les zéros servent au tri : sans eux, l'ordre alphabétique placerait `img_10` avant `img_2`.
- **`-q:v` :** qualité du JPG, de 2 à 31, échelle **inversée** : plus le chiffre est bas, meilleure est la qualité et plus le fichier est gros. 2 = quasi parfait, 31 = très dégradé.
- **Position de `-ss` :** après `-i`, FFmpeg décode les 12 premières secondes pour rien. Avant `-i`, il saute directement à 12 s, et reste précis puisque l'image est décodée (on n'est pas en `-c copy`).

| `-ss` | `real` (horloge) | `user` (calcul) |
|---|---|---|
| après `-i` | 0,8 s | 4,2 s |
| avant `-i` | 3,9 s | 0,14 s |

- **Lire `time` :** `real` = temps attendu, `user` = calcul du processeur (additionné sur tous les cœurs), `sys` = temps du système (lecture disque...). Avant `-i`, FFmpeg calcule 30 fois moins ; son `real` plus long vient de l'attente de lecture sur le NAS. Toujours mesurer plusieurs fois : la première mesure est souvent faussée.

---

## 5. Mosaïque de 4 vidéos (`xstack`)

Assemble 4 vidéos en une grille 2 x 2, en 1280 x 720 au total -> `/work/ffmpeg/mosaique.mp4`.
Indices : 4 fois `-i`, `-filter_complex`, réduire chaque vidéo de moitié avec `scale`, puis `xstack=inputs=4:layout=0_0|w0_0|0_h0|w0_h0`. Ajoute `-t 10` pour ne garder que 10 secondes.

```bash
ffmpeg -i $VIDEO -i $VIDEO2 -i $VIDEO3 -i $VIDEO4 -filter_complex "[0:v]fps=30,scale=640:-2[a]; [1:v]fps=30,scale=640:-2[b]; [2:v]fps=30,scale=640:-2[c]; [3:v]fps=30,scale=640:-2[d] ; [a][b][c][d]xstack=inputs=4:layout=0_0|w0_0|0_h0|w0_h0 " -t 10 /work/ffmpeg/mosaique.mp4
```

**Questions :** que veulent dire `[0:v]`, `[a]`, `w0`, `h0` ? Pourquoi faut-il `-filter_complex` et pas `-vf` ?

**Réponses :**
- **`[0:v]`** : le flux vidéo (`v`) de la 1re entrée (`0`, dans l'ordre des `-i`). `[0:a]` serait l'audio.
- **`[a]`** : une étiquette choisie librement, qui nomme le résultat d'un filtre pour le réutiliser plus loin.
- **`w0` / `h0`** : largeur / hauteur de la 1re entrée **de `xstack`** (`[a]`, après `scale` -> 640 x 360).
- **Le `layout`** : position `x_y` de chaque vignette, dans l'ordre des entrées :

  | `0_0` | `w0_0` |
  |---|---|
  | **`0_h0`** | **`w0_h0`** |

  -> en haut à gauche (0, 0), en haut à droite (640, 0), en bas à gauche (0, 360), en bas à droite (640, 360).
- **`-filter_complex` plutôt que `-vf`** : `-vf` = une seule entrée, une chaîne de filtres. `-filter_complex` = plusieurs entrées ou sorties, reliées par des étiquettes.

**Pièges rencontrés :**
- Un `-i` devant **chaque** entrée.
- Tout le filtre entre les **mêmes** guillemets (sinon le terminal interprète `;` et `|`).
- Rien de collé au guillemet fermant : `...w0_h0" -t 10 sortie.mp4`.
- **Vidéo figée dans VLC (192 000 images pour 10 s, `dup=191159`) :** les entrées ont une cadence variable, donc `xstack` ne sait pas quelle cadence donner à la sortie et prend le `time_base` (1/19200) -> 19 200 images/s, presque toutes dupliquées. Solution : `fps=30` sur chaque entrée avant `scale` (la virgule enchaîne deux filtres sur le même flux), pour aligner les 4 vidéos sur la même horloge.

---

## 6. Utiliser le GPU

a) Réencode `$VIDEO` avec l'encodeur GPU `h264_nvenc` -> `/work/ffmpeg/nvenc.mp4`, et compare le temps avec `libx264`.

```bash
time ffmpeg -y -i $VIDEO -r 30 -c:v h264_nvenc /work/ffmpeg/nvenc.mp4```

b) Ajoute le décodage sur GPU (`-hwaccel cuda` avant `-i`).

```bash
time ffmpeg -y -hwaccel cuda -i $VIDEO -r 30 -c:v h264_nvenc /work/ffmpeg/nvenc.mp4
```

**Questions :** quel est le gain de temps ? Pendant l'encodage, que montre `nvidia-smi` (dans un autre terminal) dans les colonnes *enc* / *dec* de `nvidia-smi dmon` ?

| | `real` (attente) | `user` (calcul CPU) |
|---|---|---|
| `libx264` : tout sur le CPU | 3,8 s | 56,6 s |
| `h264_nvenc` : encodage GPU | 2,1 s | 11,9 s |
| `-hwaccel cuda` + `h264_nvenc` : décodage + encodage GPU | 2,1 s | 4,1 s |

- **Temps d'attente :** NVENC est ~1,8 fois plus rapide. Le gain est modeste car `libx264` utilise ~15 cœurs en parallèle (56,6 / 3,8).
- **Calcul CPU, le vrai gain :** 5 fois moins avec NVENC, 14 fois moins avec le décodage GPU en plus. Sur une machine partagée, c'est du processeur laissé aux autres.
- **Pourquoi il reste du CPU :** la rotation et le changement de cadence se font sur le CPU -> chaque image fait l'aller-retour GPU -> CPU -> GPU.
- **Pourquoi `-hwaccel cuda` ne réduit pas le temps d'attente :** voir `nvidia-smi dmon` ci-dessous, l'encodeur est déjà au maximum.

**`nvidia-smi dmon` pendant l'encodage (GPU 1) :**

| Colonne | Valeur | Signification |
|---|---|---|
| `enc` | 100 % | puce d'encodage NVENC à fond -> **goulot d'étranglement** |
| `dec` | 28 % | puce de décodage NVDEC peu utilisée |
| `sm` | 16 % | cœurs de calcul CUDA (ceux de l'IA) presque au repos |
| `pwr` | 25 -> 90 W | la carte se réveille puis se rendort |

- **NVENC / NVDEC sont des puces dédiées**, séparées des cœurs CUDA : on peut encoder des vidéos pendant un entraînement sans le ralentir.
- **Un seul GPU utilisé** : FFmpeg prend le premier GPU visible. Pour utiliser les deux, lancer deux encodages en parallèle.
- **Conclusion :** sur une vidéo courte, le GPU fait surtout gagner du temps processeur. Pour tout garder sur le GPU (rotation, redimensionnement compris), il faut des filtres spéciaux (`scale_cuda`...) : c'est ce que fera DeepStream en J4.

---

## Ensuite

- `prepare_clips.py` : prépare les extraits pour DeepStream.
- `benchmark.py` : mesure GPU contre CPU et remplit le tableau comparatif.

---

## Benchmark : GPU contre CPU

```bash
python scripts/ffmpeg/benchmark.py $VIDEO
```

| Config | Temps (s) | Taille (Mo) | Vitesse | SSIM |
|---|---|---|---|---|
| `cpu_x264` | 3,9 | 16,2 | 10x | 0,981 |
| `cpu_x264_ultrafast` | 1,1 | 42,1 | 38x | 0,967 |
| `gpu_nvenc` | 2,1 | 10,5 | 19x | 0,965 |
| `gpu_nvenc` + `-hwaccel cuda` | 2,1 | 10,5 | 19x | 0,965 |

Vidéo de 40 s, toutes les configs en `-r 30`. Vitesse = durée de la vidéo / temps d'encodage. SSIM = ressemblance avec l'originale (1 = identique).

**Conclusions :**
- **Qualité :** `libx264` par défaut reste devant (0,981), mais occupe une quinzaine de cœurs.
- **`ultrafast` est un mauvais compromis :** le plus rapide, mais 2,6 fois plus gros et moins bon.
- **NVENC, le meilleur choix sur une machine partagée :** 2 fois plus rapide que `x264`, fichier le plus léger, qualité proche (0,965), CPU laissé libre. C'est l'encodeur utilisé dans `prepare_clips.py`.
- **`-hwaccel cuda` ne change rien au temps :** l'encodeur NVENC était déjà à 100 % (`nvidia-smi dmon`).
- **Limite :** NVENC vise un débit fixe, `x264` une qualité fixe (`crf=23`) -> tailles différentes. À taille égale, l'écart de qualité serait sans doute plus petit.

**Piège du SSIM :** la première version donnait ~0,90 pour tout le monde, même pour un encodage sans perte (`-crf 0`). Les images comparées étaient décalées d'une : `-r 30` et le filtre `fps=30` n'arrondissent pas pareil une vidéo à cadence irrégulière. Solution : une référence sans perte encodée exactement comme les sorties (`-r 30 -crf 0`). Leçon : tester une mesure sur un cas dont on connaît la réponse.
