# Trucs et astuces

Bloc-notes de ce que j'apprends au fil du projet.

## Docker et Dev Container

- **Reopen in Container démarre les conteneurs** : VS Code lance l'équivalent de `docker compose up -d`, donc `train` **et** `mlflow` (pas `deepstream`, qui a besoin de `--profile deepstream`).
- **Fermer VS Code n'arrête pas les conteneurs** (`"shutdownAction": "none"` dans `.devcontainer/devcontainer.json`, pour ne pas couper un entraînement). En fin de journée, sur le serveur : `docker compose down`.
- **`docker compose down` ne perd rien** : le code et `~/trafic_work` sont sur le serveur, pas dans les conteneurs. Seuls les conteneurs sont supprimés.
- **Volumes = même dossier, pas une copie** : `/workspace` dans le conteneur **est** `~/traffic-vision-tutorial` sur le serveur, et `/work` **est** `~/trafic_work`. Un `mkdir -p /work/ffmpeg` dans le conteneur crée `~/trafic_work/ffmpeg` sur le serveur. Ailleurs (`/tmp`, `/home/dev`...), ce qu'on crée disparaît avec le conteneur.
- **Deux dossiers : le code et les sorties** : le code dans le dépôt (petit, dans Git), les sorties dans `/work` (des Go, jamais dans Git, et des milliers de fichiers qui ralentiraient VS Code).
- **Voir `/work` dans VS Code** : l'explorateur ne montre que `/workspace`. *File -> Add Folder to Workspace...* -> `/work` l'ajoute à côté.
- **Un `pip install` à la main est perdu** quand le conteneur est recréé : ajouter la bibliothèque dans `docker/train/requirements.txt` puis `docker compose build`.
- **Une construction qui échoue sur une erreur absurde** (`exec: "/bin/sh": stat /bin/sh: no such file or directory` alors que l'étape d'avant a marché) : une couche du cache est abîmée, et Docker la réutilise à chaque essai (`CACHED` devant l'étape). `docker compose build --no-cache train` refait toutes les étapes de zéro (quelques minutes de plus). Vérifier d'abord que le disque n'est pas plein : `df -h /var/lib/docker`.
- **Rouvrir le projet dans le conteneur** : `F1` -> *Remote-SSH: Connect to Host...* -> le serveur ; *File -> Open Folder...* -> `~/traffic-vision-tutorial` ; `F1` -> *Dev Containers: Reopen in Container*. En bas à gauche : `Dev Container: traffic-vision-tutorial`. Plus court les fois suivantes : *File -> Open Recent* -> l'entrée `[Dev Container]`. Retour sur le serveur : *Dev Containers: Reopen Folder in SSH*.
- **Docker n'existe pas dans le conteneur** : les commandes `docker compose` se tapent dans un terminal SSH sur le serveur.
- **Un seul VS Code suffit** : dans la fenêtre du Dev Container, `Ctrl+Shift+P` -> *Terminal: Create New Integrated Terminal (Local)* (ou la flèche v à côté du **+** du panneau Terminal -> *New Terminal (Local)*) ouvre un terminal sur le PC, puis `ssh identifiant@serveur` -> on est sur le serveur, à côté du terminal du conteneur.
- **`Failed to initialize NVML: Unknown Error` dans le conteneur** (et `torch.cuda.is_available()` = `False`, `Appareil : cpu`) : le conteneur a perdu l'accès aux GPU après un rechargement de la configuration du serveur. Si `nvidia-smi` marche sur le serveur : `docker compose up -d --force-recreate train`, puis *Reload Window* dans VS Code. Ne pas exporter `CUDA_VISIBLE_DEVICES` à la main : le conteneur ne voit déjà que nos 2 GPU, numérotés 0 et 1.
- **Le conteneur `deepstream`** : il ne démarre qu'avec son profil, `docker compose --profile deepstream up -d deepstream` (même panne NVML, ou `cudaErrorNoDevice` suivi de `Failed to parse group property` et `/dev/v4l2-nvenc` : ajouter `--force-recreate`). Un shell dedans : `docker compose exec deepstream bash` (prompt `root@...:/workspace#`) ; `exit` (ou `Ctrl+D`) quitte le shell sans arrêter le conteneur, qui tourne `sleep infinity`.
- **`docker compose exec -T`** dans un script : sans terminal (TTY). Sans `-T`, une tâche planifiée (`cron`) échoue avec `the input device is not a TTY`.
- **`docker compose up -d train` recrée le conteneur du Dev Container** (VS Code l'a démarré avec ses propres étiquettes : la config diffère) et coupe la session. Dans un script : `docker compose up -d --no-recreate train`.
- **Créer les dossiers de `/work` depuis le Dev Container**, pas depuis `deepstream` : ce conteneur tourne en `root`, et un dossier créé par root ne se modifie plus depuis `train` (`Permission denied`). Rattraper : `docker compose exec deepstream chown $(id -u):$(id -g) /work/...` depuis le terminal SSH (`$(id -u)` est calculé sur le serveur).

## Réseau

- **MLflow s'ouvre sur `localhost`** : VS Code fait passer le port dans le tunnel SSH. Le navigateur du PC parle à `localhost:5000`, c'est le MLflow du serveur qui répond.
- **Le nom `mlflow` n'existe que dans le réseau Docker Compose** : depuis le conteneur `train`, `http://mlflow:5000` ; depuis le shell SSH du serveur, `Could not resolve host: mlflow` (il faut `localhost:<MLFLOW_PORT>`, voir `.env`) ; depuis le PC, le lien de l'onglet *Ports*. Regarder le prompt pour savoir où on est (`identifiant@serveur` = le serveur, `dev@...:/workspace` = le conteneur).
- **Pas de `curl` dans le conteneur** : Python fait la requête, `python -c "import urllib.request as u; print(u.urlopen('http://mlflow:5000/health', timeout=5).read())"` (attendu : `b'OK'`). Avec `curl`, `-sS -m 5 -w ' -> code %{http_code}\n'` affiche les erreurs, abandonne après 5 s et donne le code HTTP (`/health` répond `OK` sans retour à la ligne, collé au prompt).
- **`curl` marche mais pas `docker pull`** : une image vient de deux endroits, le registre (la liste des fichiers) et un CDN (les fichiers eux-mêmes). Il faut que les deux soient ouverts.
- **Tester un accès sans rester bloquée** : `curl -sI --max-time 10 https://site; echo "code retour : $?"` (0 = OK, 28 = timeout, 7 = connexion impossible).

## Terminal

- **`~`** = mon dossier personnel, quel que soit son vrai chemin.
- **`tail -1 fichier`** : dernière ligne ; **`tail -f fichier`** : suit le fichier en direct (Ctrl+C pour sortir). **`head -5`** : les 5 premières lignes.
- **Lancer une commande longue en arrière-plan** : `nohup commande > ~/fichier.log 2>&1 &`. Elle continue même si la connexion SSH coupe ; on suit avec `tail -f ~/fichier.log`.
- **Enchaîner des commandes** : `a && b` lance `b` seulement si `a` a réussi. En arrière-plan : `nohup sh -c "a && b" > fichier.log 2>&1 &`.
- **`echo $?`** : code retour de la dernière commande (0 = succès).
- **`mkdir -p dossier`** : crée aussi les dossiers intermédiaires, et ne râle pas si le dossier existe déjà.
- **`mv ancien nouveau`** : renomme (ou déplace) un fichier.
- **`ls dossier | wc -l`** : compte les fichiers d'un dossier (`wc -l` compte les lignes).
- **Tab** : complète un nom de fichier ou de dossier existant (évite les fautes de frappe dans les chemins).
- **Variable** : `VIDEO=/chemin/video.mov` puis `$VIDEO` dans les commandes. Elle disparaît quand on ferme le terminal.
- **`time commande`** : `real` = temps attendu à l'horloge, `user` = calcul du processeur (additionné sur tous les cœurs, peut dépasser `real`), `sys` = temps du système (lecture disque...). `real` élevé avec `user` faible = on attend (disque, NAS, réseau). Toujours mesurer plusieurs fois : la première mesure est souvent faussée.
- **Un script bash** : `set -euo pipefail` en tête (s'arrêter à la 1re erreur, refuser une variable non définie) ; `${1:?message}` = le 1er argument, arrêt avec le message s'il manque ; `NOM=$(commande)` (sans espace autour du `=`) ; `"$VAR"` toujours entre guillemets ; `echo "..." >&2` écrit sur la sortie d'erreur ; `[[ "$X" != /work/* ]]` teste le début d'un texte. `cd "$(dirname "$0")"` = le dossier du script, d'où qu'on le lance. Le lancer avec `bash script.sh` (pas besoin du droit d'exécution).
- **`cat > fichier <<'EOF'` ... `EOF`** : une commande qui **écrit** les lignes entre les deux `EOF` dans le fichier. Se colle dans le terminal ; ce n'est pas le contenu du script.
- **`diff a b`** : les lignes qui diffèrent entre deux fichiers (`<` le 1er, `>` le 2e). Pour vérifier qu'un script n'a changé que ce qu'il fallait.
- **`tail -f` ne s'arrête jamais tout seul**, même quand le script a fini : il attend de nouvelles lignes. `Ctrl+C` arrête le `tail`, pas le script lancé avec `nohup ... &`. `jobs` liste les tâches en arrière-plan de ce terminal (rien = plus rien ne tourne).

## Git

- **`.env` n'est jamais commité** : il contient les valeurs propres à la machine. `.env.example` sert de modèle.
- **`git status` avant chaque commit** : la liste `Untracked files` montre les fichiers jamais commités. C'est ainsi qu'on repère une copie inattendue (un `scripts/train.py` modifié alors que c'est `scripts/pytorch/train.py` qu'on lançait). Avant de lancer un script, vérifier le chemin dans l'onglet VS Code.
- **`git pull` refusé** (`Your local changes ... would be overwritten`) : le même fichier a été modifié ici et dans le commit à récupérer. Modifier un fichier d'un seul côté (PC ou serveur) entre deux synchronisations. Si la version locale ne compte pas : `git restore <fichier>`, puis `git pull`.
- **`git push` refusé** (`fetch first`) : l'autre machine a poussé entre-temps. `git pull --rebase` récupère ses commits et replace les miens par-dessus, sans commit de fusion, puis `git push`.

## Vidéo et FFmpeg

### Commandes utiles (à copier-coller)

Avant : `VIDEO=/datasets/bdd100k/videos/test/<fichier>.mov` (et `export VIDEO` pour un script).

```bash
# Inspecter
ffprobe -v error -select_streams v:0 -show_entries stream=codec_name,width,height,avg_frame_rate,duration -of csv=p=0 $VIDEO   # résumé sur une ligne
ffprobe -v error -select_streams v:0 -show_streams $VIDEO | grep -i -E "rotat|width|height"                                   # rotation
ffprobe -v error -show_entries stream=index,codec_type -of default=nw=1 $VIDEO                                                # liste des flux (vidéo, audio)
ffprobe -v error -show_entries format=size,duration -of default=nw=1 sortie.mp4                                              # taille et durée du fichier

# Couper (de 5 s à 15 s)
ffmpeg -ss 5 -i $VIDEO -t 10 -c copy extrait.mp4                     # instantané, coupe sur une image clé
ffmpeg -ss 5 -i $VIDEO -t 10 -r 30 -c:v libx264 extrait.mp4          # précis, réencodé

# Redimensionner (largeur 640, hauteur paire calculée)
ffmpeg -i $VIDEO -r 30 -vf scale=640:-2 petit.mp4

# Extraire des images
ffmpeg -i $VIDEO -vf fps=1 -q:v 2 images/img_%03d.jpg                # 1 image par seconde
ffmpeg -ss 12 -i $VIDEO -frames:v 1 image_12s.jpg                    # une seule image, à 12 s

# Mosaïque 2x2
ffmpeg -i $V1 -i $V2 -i $V3 -i $V4 -filter_complex "[0:v]fps=30,scale=640:-2[a];[1:v]fps=30,scale=640:-2[b];[2:v]fps=30,scale=640:-2[c];[3:v]fps=30,scale=640:-2[d];[a][b][c][d]xstack=inputs=4:layout=0_0|w0_0|0_h0|w0_h0" -t 10 mosaique.mp4

# Encoder sur le GPU
ffmpeg -y -i $VIDEO -r 30 -an -c:v h264_nvenc sortie.mp4                    # encodage NVENC
ffmpeg -y -hwaccel cuda -i $VIDEO -r 30 -an -c:v h264_nvenc sortie.mp4      # + décodage NVDEC

# Mesurer la qualité (référence sans perte à la même cadence)
ffmpeg -y -i $VIDEO -r 30 -an -c:v libx264 -crf 0 reference.mp4
ffmpeg -i sortie.mp4 -i reference.mp4 -lavfi "[0:v][1:v]ssim" -f null - 2>&1 | grep All
```

Préfixer par `time` pour chronométrer. Sur le serveur, `nvidia-smi dmon` montre l'activité des puces vidéo.

### Astuces

- **Trois façons d'interroger `ffprobe`** :
  - coup d'œil rapide (résumé) : `ffprobe -hide_banner $VIDEO`
  - tous les champs du flux, un par ligne : `ffprobe -v error -select_streams v:0 -show_streams $VIDEO` (les noms servent dans `-show_entries stream=...`, sauf les `TAG:...` et la section `[SIDE_DATA]`). Chercher un détail : `| grep -i <mot>`
  - dans un script, seulement les champs voulus : `-show_entries stream=codec_name,width,height`
- **`-show_streams` / `-show_format`** : le premier décrit les flux (vidéo, audio), le second le fichier (durée totale, taille, débit global, conteneur).
- **`ffprobe` sans option ne sert presque jamais** : surtout la bannière de compilation, et pas la taille du fichier. Taille : `ls -lh /work/ffmpeg/` (`-h` = en Ko/Mo/Go).
- **`-show_entries` par section** :

  | Écriture | Résultat |
  |---|---|
  | `-show_entries format=size,duration` | ces deux champs du fichier |
  | `-show_entries format` | tous les champs du fichier (= `-show_format`) |
  | `-show_entries stream` | tous les champs des flux (= `-show_streams`) |
  | `-show_entries stream=width:format=size` | des champs des deux sections, séparés par `:` |

  Résolution + taille + durée en une commande : `ffprobe -v error -select_streams v:0 -show_entries stream=width,height:format=size,duration -of default=nw=1 fichier.mp4`

- **Pas de champ `fps` dans `ffprobe`** : la cadence est une fraction. `30/1` = 30 i/s, `30000/1001` = 29,97 i/s (norme TV, exacte en fraction, pas en décimal).
- **`avg_frame_rate` = la vraie cadence moyenne** (nb d'images / durée). `r_frame_rate` est devinée à partir du plus petit écart entre deux images : si elle vaut le double, la cadence est irrégulière.
- **Cadence variable (VFR)** : les vidéos BDD100K viennent de téléphones, qui n'enregistrent pas les images à intervalle parfaitement régulier. Pour DeepStream ou un benchmark, on force une cadence constante en réencodant.
- **`time_base`** : l'unité des horodatages du fichier. Avec `1/19200`, une image à 30 i/s dure 640 " tics ".
- **Vidéos stockées tournées** : les vidéos BDD100K sont stockées en portrait (`width=720`, `height=1280`) avec une indication de rotation (`TAG:rotate=270` / `rotation=90`, le même quart de tour compté dans deux sens). `ffmpeg` et les lecteurs l'appliquent tout seuls ; DeepStream non. Trouver ces infos : `ffprobe -v error -select_streams v:0 -show_streams $VIDEO | grep -i -E "rotat|width|height"`.
- **Ordre des colonnes de `-of csv`** : c'est l'ordre interne de `ffprobe`, pas celui de `-show_entries`. `-of default=nw=1` affiche le nom de chaque valeur.
- **Images I, P, B** : I = image complète ; P = différences avec une image précédente ; B = différences avec une image précédente **et** suivante (la plus petite).
- **Ordre de décodage != ordre d'affichage** : à cause des images B, le fichier stocke une image suivante avant celle qui en a besoin. `-show_entries packet=pts_time` donne l'ordre du fichier ; `| sort -n` remet dans l'ordre d'affichage.
- **Structure d'une commande `ffmpeg`** : `ffmpeg [options entrée] -i entrée [options sortie] sortie`. La position compte : `-c copy` avant `-i` -> `Unknown decoder 'copy'`. FFmpeg ne crée pas les dossiers de sortie.
- **`-ss` avant ou après `-i`** : avant = saut direct au point de départ (rapide) ; après = tout est décodé depuis le début (lent). Avec réencodage, les deux sont précis.
- **`-c copy` coupe sur une image clé** : sans décodage, l'extrait ne peut commencer que sur une image I, d'où un léger décalage (10,06 s au lieu de 10 s). Très rapide, mais garde la rotation et les pixels d'origine.
- **Rotation automatique** : dès que FFmpeg décode, il applique la rotation (désactivable avec `-noautorotate` avant `-i`). Un réencodage donne donc du vrai 1280 x 720 sans indication de rotation.
- **Images dupliquées** : en réencodant une vidéo à cadence variable vers du MP4, FFmpeg prend `r_frame_rate` (59,94) et duplique des images. La dernière ligne de `ffmpeg` le montre (`frame=... dup=... drop=...`). Forcer la cadence : `-r 30` après `-i`.
- **Filtres** : `-vf filtre=paramètres` (*video filter*). `-v` n'est pas " vidéo " mais le niveau de messages (`-v error`). Doc d'un filtre : `ffmpeg -h filter=scale`.
- **Redimensionner** : `-vf scale=640:-2`. `-2` = hauteur calculée pour garder les proportions **et paire** (H.264 en `yuv420p` stocke une couleur par bloc de 2 x 2 pixels) ; `-1` peut donner une dimension impaire -> `height not divisible by 2`. `iw` / `ih` = dimensions d'entrée (`scale=iw/2:ih/2`).
- **La taille ne suit pas le nombre de pixels** : 4 fois moins de pixels -> fichier ~3,3 fois plus léger, car l'encodeur vise une qualité constante.
- **Extraire des images** : `-vf fps=1 img_%03d.jpg` (une par seconde ; `%03d` = numéro sur 3 chiffres avec zéros, pour que le tri alphabétique soit le bon). Une seule image : `-ss 12 -i ... -frames:v 1 image.jpg`. Qualité JPG : `-q:v` de 2 (meilleure, plus gros) à 31 (pire).
- **`-r 30` ou `fps=30`** : même effet (cadence constante, en dupliquant ou supprimant des images). `-r` est une option de sortie ; `fps` est un filtre, qu'on place où on veut dans une chaîne.
- **Une option qui attend une valeur " mange " l'argument suivant** : `-hwaccel -i $VIDEO` -> `-i` devient la valeur de `-hwaccel`, et `$VIDEO` un fichier de sortie. Toujours `-hwaccel cuda`.
- **`-filter_complex`** (plusieurs entrées ou sorties) : `[0:v]` = flux vidéo de la 1re entrée ; `[a]` = étiquette choisie ; `,` enchaîne deux filtres sur le même flux ; `;` sépare deux chaînes. Tout le filtre entre guillemets, rien de collé au guillemet fermant.
- **Mosaïque figée = 19 200 images/s** : avec des entrées à cadence variable, `xstack` prend le `time_base` (1/19200) comme cadence et duplique tout (`dup=191159`). Remède : `fps=30` sur chaque entrée avant `xstack`.
- **`-y`** juste après `ffmpeg` : écrase la sortie sans poser la question.
- **NVENC / NVDEC = puces dédiées**, séparées des cœurs CUDA : encoder une vidéo ne ralentit pas un entraînement. `nvidia-smi dmon` (sur le serveur) montre en direct `enc` / `dec` (puces vidéo) et `sm` (cœurs de calcul). `enc` à 100 % = l'encodeur est le goulot.
- **SSIM** (ressemblance avec l'originale, 1 = identique) : `ffmpeg -i encodee.mp4 -i reference.mp4 -lavfi "[0:v][1:v]ssim" -f null - 2>&1 | grep All`. La référence doit avoir exactement les mêmes images : avec une vidéo à cadence variable, en fabriquer une sans perte comme les sorties (`-r 30 -c:v libx264 -crf 0`).
- **Tester une mesure sur un cas connu** : un SSIM de 0,90 pour tout le monde, même sans perte, révélait des images décalées d'une.
- **Voir un résultat sans rien transférer** : extraire une image et l'ouvrir dans VS Code : `code /work/ffmpeg/apercu.jpg`. Garder VLC pour ce qui bouge.
- **Assembler deux vidéos** : `-filter_complex` ; les entrées s'appellent `[0:v]`, `[1:v]`, les filtres s'enchaînent par des virgules, `;` sépare deux chaînes et `[nom]` nomme une sortie intermédiaire. `hstack=inputs=2` (côte à côte, même hauteur exigée), `vstack`, `xstack`. Sans `shortest=1`, la plus courte reste figée sur sa dernière image.
- **`scale=1920:-2`** : la hauteur qui garde les proportions, et paire (exigé par H.264). `-1` peut donner une hauteur impaire.
- **`drawtext=text='...':x=(w-text_w)/2:y=20:fontsize=36:fontcolor=white:box=1:boxcolor=black@0.5`** : un titre centré sur un bandeau. `:` sépare les options : pas de `:` ni d'apostrophe dans le texte (ou les échapper).
- **Une vidéo de test sans fichier** : `-f lavfi -i testsrc=size=320x240:duration=3` (mire avec compteur d'images), `smptebars` (barres). `-f lavfi` seulement pour ces sources fabriquées, jamais devant un vrai fichier.
- **Compter les images d'une vidéo** : `ffprobe -v error -count_frames -select_streams v:0 -show_entries stream=nb_read_frames -of csv=p=0 video.mp4`.
- **Compter les écarts entre images** : `ffprobe -v error -select_streams v:0 -show_entries packet=pts_time -of csv=p=0 $VIDEO | sort -n | awk 'NR>1 {printf "%.4f\n", $1-prev} {prev=$1}' | sort | uniq -c`

### Images I, P, B et cadence : le récapitulatif

Une vidéo ne stocke pas chaque image en entier :

| Type | Contenu | Poids | Pour la décoder |
|---|---|---|---|
| **I** (image clé) | l'image complète, comme un JPEG | lourd | rien d'autre |
| **P** (prédite) | les différences avec une image **précédente** | léger | l'image d'avant |
| **B** (bidirectionnelle) | les différences avec une image **précédente et une suivante** | très léger | l'image d'avant et celle d'après |

- **GOP** (*group of pictures*) : le bloc d'une image I à la suivante, par exemple `I B B P B B P ... I`.
- **Couper** : `-c copy` ne peut commencer que sur une image I (une P seule est illisible), d'où une coupe imprécise ; réencoder crée une nouvelle image I à l'endroit exact.
- **DTS / PTS** : avec des images B, on décode dans un ordre et on affiche dans un autre. Chaque image a donc deux horodatages : le DTS (quand la décoder) et le PTS (quand l'afficher).

Les problèmes de cadence des vidéos BDD100K ont tous la même cause : la **cadence variable** des téléphones (une image quand le téléphone peut, avec son horodatage, compté en tics de `time_base` = 1/19200 s).

| Situation | Ce que fait FFmpeg sans consigne | Remède |
|---|---|---|
| Réencodage simple | prend `r_frame_rate` (59,94) et duplique chaque image (x2) | `-r 30` |
| Mosaïque `xstack` | prend le `time_base` comme cadence : 19 200 i/s, vidéo figée | `fps=30` sur **chaque** entrée |
| Comparaison SSIM | compare l'image n de A à l'image n de B, décalées dans le temps | référence sans perte à `-r 30` |

> Les images I, P, B disent **où** on peut couper ; la cadence variable dit **pourquoi** il faut toujours forcer `-r 30` / `fps=30` dès qu'on réencode, assemble ou compare.

## Python

- **Lancer une commande** : `subprocess.run(["ffmpeg", "-i", str(video), ...], check=True)`. Chaque élément de la liste = un mot de la commande, en texte (`str(DURATION)`), sans les guillemets du terminal. `check=True` = erreur Python si la commande échoue.
- **Récupérer la sortie** : `capture_output=True, text=True` puis `result.stdout`. FFmpeg écrit ses messages (et le SSIM) dans `result.stderr`.
- **Découper un texte** : `"h264,1280,720".split(",")` -> `["h264", "1280", "720"]` (des textes : comparer à `"1280"`, ou convertir avec `int()` / `float()`).
- **Arguments du script** : `sys.argv[1]` = le premier mot après le nom du script (`python script.py $VIDEO`).
- **Constantes** : variables en majuscules en haut du fichier (`DURATION = 15`), utilisables partout.
- **`return`** : une fonction doit renvoyer son résultat, sinon il est perdu. `raise NotImplementedError` = " pas encore écrit ", à supprimer.
- **`assert condition, "message"`** : sans parenthèses. `assert(a, b)` vérifie un couple, toujours vrai -> ne vérifie rien. `assert` arrête le script au premier échec ; pour tout lister, `if` + `print`.
- **Tranches** : `liste[:10]` (10 premiers), `liste[-3:]` (3 derniers), `liste[::5]` (un sur 5).
- **Hasard reproductible** : `random.seed(0)` puis `random.sample(sorted(liste), 10)`. L'ordre d'`iterdir()` est quelconque, pas aléatoire.
- **Versions épinglées** (`==`) : une version peut ne pas exister (`onnxruntime-gpu==1.20.1`), et une dépendance non épinglée peut tout casser en sortant une nouvelle version (`sqlalchemy` 2.1 avec MLflow 2.22).
- **Compréhension de liste** : `[n * n for n in nombres]` = une boucle qui construit une liste. Deux boucles : les `for` dans le même ordre que des boucles imbriquées, `[label for image in frames for label in image["labels"]]`. Filtre : `if ...` à la fin.
- **Premier élément qui correspond** : `next(x for x in liste if condition)`, s'arrête dès qu'il trouve.
- **Compter** : `Counter(liste)` (`from collections import Counter`), `.most_common()` pour trier. Une somme de booléens compte les `True` : `sum(b for b in ...) / len(...)` = une proportion.
- **Clé absente ou `None`** : `d.get("labels") or []` donne toujours une liste, vide au pire. `for x in None` plante.
- **`in` sur un dictionnaire teste les clés** : `"motor" in CLASSES`. Les valeurs : `CLASSES.values()`, les paires : `.items()`.
- **`()` / `[]` / `{}`** : tuple (non modifiable, pas de `.append`), liste, dictionnaire (`d["cle"] = valeur`).
- **Importer une fonction d'un script pour la tester** : `from build_csv import frame_to_rows` depuis son dossier. `if __name__ == "__main__":` empêche `main()` de se lancer à l'import.
- **Dans un script, rien ne s'affiche sans `print`** (contrairement au Python interactif).
- **Fonction ou classe sans parenthèses** : `build_transforms`, `nn.CrossEntropyLoss`, `time.time` désignent la fonction ou la classe elle-même ; il faut `()` pour l'appeler. Souvent aucune erreur sur le moment, le problème apparaît plus loin.
- **Affectation multiple** : `a, b = f(), g(a)` calcule tout le côté droit **avant** de remplir `a` -> `NameError`. Une ligne par variable quand l'une dépend de l'autre.
- **Formats dans une f-string** : `{x:.3f}` (3 décimales), `{x:.1%}` (x 100, 1 décimale, `%`), `{x:.0f}` (entier). Guillemets simples dedans : `f"{d['loss']:.3f}"`. Des f-strings à la suite entre parenthèses sont collées en une seule chaîne.
- **`enumerate` et `zip`** : `for i, x in enumerate(liste)` donne le numéro et l'élément (sans déballer : un couple `(0, "car")`). `zip(a, b)` associe deux listes élément par élément ; il ne s'affiche pas (`<zip object>`), il se parcourt : `for nom, r in zip(CLASSES, recall):`.
- **Coller un bloc dans `python` (`>>>`)** : l'interpréteur a besoin d'une **ligne vide** pour savoir qu'un bloc indenté (`with`, `for`, `if`) est fini. Une ligne collée juste derrière -> `SyntaxError`, et **tout le bloc** est refusé (d'où un `NameError` ensuite). Dans un fichier `.py`, pas besoin.
- **`with` = gestionnaire de contexte** : `with torch.no_grad():` (avec les deux-points) n'agit que sur le code indenté dessous. `torch.no_grad()` seul sur une ligne ne fait rien.
- **`==` compare, `&` est un ET bit à bit** : pour savoir si deux tableaux sont égaux élément par élément, `a == b`.
- **Format scientifique** : `{x:.2e}` -> `1.26e-05`.
- **Boucler sur les éléments, pas sur les indices** : `for i in range(len(l))` puis `l[i]` se remplace presque toujours par `for x in l` (ou `enumerate` si le numéro sert vraiment). Avec une compréhension de liste, `weights = [N / (K * n) for n in comptes]` remplace `list()` + `.append` dans une boucle.
- **Une liste ne se divise pas** : `[3, 6] / 2` -> `TypeError`. Python pur n'applique pas une opération à chaque élément (numpy et torch, si) : compréhension de liste.
- **Compter sans construire de liste** : `sum(1 for f in dossier.glob("*.jpg"))`. `len(dossier.glob(...))` plante : un `glob` se parcourt, il n'a pas de longueur.
- **Une erreur qui ne correspond pas à la ligne affichée** : Python affiche la ligne en relisant le fichier **au moment de l'erreur**, mais il exécute la version lue **au lancement**. Fichier enregistré pendant que le script tournait -> l'erreur vient de l'ancienne version. Relancer.
- **Des chaînes collées** : `"abc" "def"` (sans virgule) = `"abcdef"`. Pratique pour couper une longue chaîne sur plusieurs lignes ; mais une virgule entre les morceaux en fait **plusieurs éléments** d'une liste (un filtre FFmpeg coupé en deux). `""abc` (deux guillemets) = `SyntaxError`.
- **Attribut ou méthode** : `x.name` est une valeur, `x.name(...)` l'appelle comme une fonction (`'str' object is not callable` si c'est un texte).

### pandas

- **Lire ou écrire** : `df[...]` à **droite** du `=` lit une copie (`df = df[condition]`, sinon le filtre est perdu) ; à **gauche** du `=`, on écrit dans `df` (`df["split"] = "train"`).
- **Filtrer** : `df[condition]`. Combiner avec `&` (et), `|` (ou), `~` (non), **jamais `and` / `or`** (erreur `truth value of a Series is ambiguous`), et une parenthèse autour de chaque comparaison : `df[((df.x2 - df.x1) >= 32) & (df["occluded"] == False)]` (`&` passe avant `>=`).
- **Modifier certaines lignes** : `df.loc[lignes, "colonne"] = valeur`, par exemple `df.loc[df["image"].isin(tirees), "split"] = "val"`.
- **Tirage reproductible** : `pd.Series(liste).sample(frac=0.1, random_state=0)`. Valeurs distinctes d'une colonne : `df["image"].unique()`.
- **Tableau croisé** : `pd.crosstab(df["class"], df["split"])`, avec les colonnes elles-mêmes, pas leurs noms.
- **Paquets** : `for (split, cls), g in df.groupby(["split", "cls"]):` donne à chaque tour le nom du paquet et son petit tableau `g`.
- **Recoller des tableaux** : ranger les morceaux dans une liste Python (`.append`, rapide), puis **un seul** `pd.concat(liste)` à la fin. `df.append` n'existe plus depuis pandas 2.0 (il recopiait tout le tableau à chaque ajout).
- **`sample(n=...)` ne tire pas plus de lignes qu'il n'y en a** : `g.sample(n=min(len(g), 20000), random_state=0)`.
- **Parcourir les lignes** : `for row in df.itertuples():` puis `row.x1`. Une colonne nommée `class` (mot réservé) se renomme au chargement : `.rename(columns={"class": "cls"})`. Valeur de la première ligne : `df["split"].iloc[0]`.
- **Ensembles** : `set(df["image"])` = les valeurs sans doublons ; `a & b` = leur intersection, vide (`set()`, faux dans un test) si rien en commun. Sur deux colonnes pandas, `&` est un ET ligne par ligne, pas une intersection.

### Images (PIL)

- `img = Image.open(chemin)`, `largeur, hauteur = img.size` (dans cet ordre), `img.crop((gauche, haut, droite, bas))` avec **un seul** argument, un tuple d'entiers, puis `.save(chemin)`.
- Une zone qui dépasse l'image est remplie de noir : borner avec `max(0, ...)` et `min(largeur, ...)`.
- Ouvrir une image coûte cher (lecture sur le NAS + décodage du JPEG) ; la découper ne coûte presque rien : ouvrir une fois, découper tout ce qu'il faut.

### Chemins (`pathlib`)

- Assembler avec `/` : `OUT_DIR / split / cls / "nom.jpg"` (pas de `+` avec un `Path`). `Path("a/b.jpg").stem` = `"b"` (nom sans extension).
- Un texte n'est pas un `Path` : `"a" / "b"` -> `TypeError`. Convertir d'abord : `Path(texte) / "model.onnx"`. Trouver un fichier sans connaître son nom : `next(Path(d).glob("*.onnx"))` (le premier trouvé).
- Insérer des valeurs dans un texte : `f"{stem}_{n}.jpg"`. Compter les fichiers d'un dossier : `len(list(dossier.iterdir()))`.

## Données

- **Découper les splits par image (ou par vidéo), jamais par objet** : deux découpes d'une même photo dans train et val = fuite, score trop optimiste.
- **Trois splits** : train pour apprendre, val pour régler, test jamais regardé avant la note finale. Le test garde la répartition réelle des classes ; le plafond (`MAX_PER_CLASS`) ne s'applique qu'à train et val.
- **Comparer deux comptages qui doivent concorder** (CSV <-> dossiers) : c'est ainsi qu'un `KEEP_TRUNCATED = False` oublié s'est vu.
- **Déséquilibre** : 64 `car` pour 1 `bus` ; un modèle qui répond toujours " car " aurait 93 % de précision globale. Regarder le F1-score par classe.

## PyTorch

- **Poids pré-entraînés et `TORCH_HOME`** : torchvision cherche les poids dans `$TORCH_HOME/hub/checkpoints/` et ne les télécharge que s'ils n'y sont pas. Par défaut ce dossier est dans le conteneur (`~/.cache/torch`), perdu quand il est recréé ; ici `TORCH_HOME=/work/torch` (fixé dans `docker-compose.yml`) le met sur le serveur. Comme `download.pytorch.org` est bloqué : télécharger le `.pth` sur le PC, le glisser dans `/work/torch/hub/checkpoints/` avec VS Code, garder le nom exact (`resnet18-f37072fd.pth`) et vérifier avec `sha256sum` (doit commencer par `f37072fd`). Si torchvision affiche `Downloading: ...`, le fichier n'est pas au bon endroit ou pas au bon nom.
- **Variable d'environnement du conteneur** : modifier `environment:` dans `docker-compose.yml` ne suffit pas, il faut recréer le conteneur (`docker compose up -d` sur le serveur). Vérifier avec `echo $TORCH_HOME`.
- **Ordre des dimensions** : PIL donne `img.size = (largeur, hauteur)`, un tenseur image est `(canaux, hauteur, largeur)` = `(3, 224, 224)`, un lot `(N, C, H, W)` (NCHW, aussi attendu par ONNX et DeepStream). `ToTensor` permute les axes et divise par 255 (valeurs 0...1) : ne jamais permuter soi-même avant.
- **Normalisation ImageNet** : `MEAN` / `STD` = moyenne et écart-type des pixels d'ImageNet, canal par canal (R, V, B, sur l'échelle 0...1). `Normalize` fait `(x - moyenne) / écart-type` -> valeurs centrées autour de 0 (~ -2 à +2,6). On garde la règle du pré-entraînement même si nos images ont d'autres statistiques : le réseau attend ces " unités ", et ses `BatchNorm` absorbent le petit décalage.
- **Transformations (`T.Compose`)** : une chaîne d'étapes, appelée comme une fonction (`transform(img)`). Étapes sur l'image PIL d'abord (`Resize`, `RandomHorizontalFlip`, `ColorJitter`), puis `ToTensor`, puis `Normalize` sur le tenseur. Le hasard est retiré à chaque lecture : la même image arrive différente à chaque époque.
- **Augmentations et `shuffle` en train seulement** : en train, elles aident à généraliser, et sans mélange les lots ne contiendraient qu'une classe (rangées par dossier). En val, on veut des images proches du terrain et identiques d'une évaluation à l'autre, pour comparer les époques et les runs ; l'ordre n'y change rien (pas d'apprentissage).
- **`Dataset`** : `__init__` dresse une fois la liste `(chemin, label)` sans ouvrir d'image ; `__len__` = sa longueur ; `__getitem__(i)` ouvre l'image no `i` (`.convert("RGB")`), la transforme, renvoie `(image, label)`. Le format de retour est libre (couple, dictionnaire...) : le `DataLoader` assemble les lots en suivant sa structure, et la boucle doit le déballer pareil (`for images, labels in loader`). La transformation (train ou val) est choisie par qui crée le dataset, pas dans `__getitem__`.
- **`torch.load(chemin, weights_only=True, map_location=device)`** : un `.pt` est un *pickle*, qui peut exécuter du code au chargement ; `weights_only=True` n'accepte que des tenseurs (suffisant pour un `state_dict`) et fait taire le `FutureWarning`. `map_location` charge directement sur le bon appareil.
- **Taille du lot (`BATCH_SIZE`)** : pas de valeur " juste ", un compromis. Trop petit (8) : GPU sous-utilisé, gradient bruité, `BatchNorm` peu fiable sous 16-32. Trop grand (2048) : mémoire GPU dépassée, peu de pas par époque, généralise souvent moins bien. 128 avec ResNet-18 en 224 x 224 : quelques Go de mémoire, environ 420 pas par époque. Le taux d'apprentissage va avec : un lot 4 fois plus grand demande souvent un `LR` plus grand. Les puissances de 2 sont surtout une habitude.
- **`pin_memory=True`** : le `DataLoader` range les lots en mémoire verrouillée (*pinned*), la seule que la copie RAM -> GPU sait lire directement. Sans elle, PyTorch fait une copie intermédiaire en plus. Permet aussi `.to(device, non_blocking=True)` : la copie du lot suivant se fait pendant que le GPU calcule. Inutile sans GPU (dans un test, par exemple).
- **Un `DataLoader` ne s'indexe pas, il se parcourt** : pas de `loader[0]`. `iter(loader)` commence un parcours (mélange si `shuffle=True`, démarre les processus), `next(...)` donne l'élément suivant. `next(iter(loader))` = le **premier lot** (`batch_size` images d'un coup), pratique pour un test ou pour regarder un lot. Une boucle `for` fait `iter` puis `next` à chaque tour, jusqu'à `StopIteration`.
- **Logits et softmax** : le modèle sort un score par classe (*logits*), n'importe quel réel, pas une probabilité (forme `(lot, 5)`). `torch.softmax(logits, dim=1)` les rend positifs et de somme 1. On ne met pas la softmax dans le modèle : `CrossEntropyLoss` la fait elle-même (plus stable), et `argmax` donne la même classe sur logits et probabilités.
- **Perte (`loss_fn`)** : mesure à quel point le modèle se trompe, **un seul nombre** pour tout le lot (la moyenne). `CrossEntropyLoss` = `-log(probabilité donnée à la bonne classe)` : 0,1 si 90 %, 4,6 si 1 %. Au départ, au hasard entre 5 classes : environ `log(5) ~ 1,6`. Elle se crée avec des parenthèses : `nn.CrossEntropyLoss()`.
- **Optimiseur (`optimizer`)** : modifie les poids pour faire baisser la perte. `loss.backward()` calcule, pour chaque poids, dans quel sens le bouger (le gradient) ; `optimizer.step()` les bouge d'un petit pas (taille réglée par `lr`) ; `optimizer.zero_grad()` efface les gradients du lot précédent (sinon ils s'additionnent). Il reçoit la liste des poids à modifier, `model.parameters()` : créer le modèle (et le `.to(device)`) **avant** l'optimiseur. AdamW = descente de gradient qui adapte le pas de chaque poids.
- **Pourquoi `zero_grad` n'est pas automatique** : l'accumulation est parfois voulue. Lot de 512 alors que seulement 128 tiennent en mémoire : 4 `backward()` (perte divisée par 4), puis un seul `step()`. Lightning le fera seul (`Trainer(accumulate_grad_batches=4)`).
- **Les 5 étapes d'un pas d'apprentissage** : `.to(device)` -> `logits = model(images)` -> `loss = loss_fn(logits, labels)` -> `optimizer.zero_grad()` + `loss.backward()` -> `optimizer.step()`.
- **`.to(device)` sur un tenseur renvoie une copie** : `images = images.to(device)`, sinon la copie est perdue (`Expected all tensors to be on the same device`). Exception : `model.to(device)` déplace le modèle sur place.
- **`loss.item()`** : `loss` est un tenseur GPU relié au graphe de calcul ; `.item()` en tire un `float` Python. `total_loss += loss` sans `.item()` garde les graphes de tous les lots -> la mémoire GPU sature. `loss.item() * len(labels)` puis division par `n` : moyenne juste, même si le dernier lot est plus petit.
- **`model.train()` / `model.eval()`** : ne lancent rien, changent le mode de certaines couches. `BatchNorm` : statistiques du lot en cours (train) ou moyenne mémorisée (eval) ; `Dropout` : actif (train) ou non (eval). Oublier `model.eval()` fausse le score de val sans erreur.
- **`torch.no_grad()`** (ou `@torch.no_grad()` sur une fonction) : pas de graphe de gradients, plus rapide et moins de mémoire. Pour la validation et l'inférence.
- **Matrice de confusion** : `confusion[vrai, prédit]`. Diagonale = bonnes réponses ; rappel d'une classe = diagonale / somme de sa ligne. Remplissage sans boucle : numéroter les cases `vrai * 5 + prédit`, puis `torch.bincount(codes, minlength=25).reshape(5, 5)`.
- **Accuracy équilibrée** = moyenne des rappels par classe. Sur val (20 000 `car` sur 23 856) : un modèle qui répond toujours " car " aurait 84 % d'accuracy, mais 20 % d'accuracy équilibrée.
- **Essai rapide (`LIMIT_BATCHES`)** : val n'est pas mélangé et rangé par classe, donc 20 lots = que des `car` : accuracy sans intérêt et accuracy équilibrée `nan` (0 / 0 pour les classes absentes). Normal ; disparaît sur val complet. `None` désactive la limite, pas `0`.
- **Classe prédite = `logits.argmax(dim=1)`** : les logits sont `(images, classes)`, on cherche le maximum le long des classes -> forme `(N,)`, comme `labels`. Sans `dim`, `argmax` aplatit tout et renvoie un seul nombre ; `dim=0` donne, pour chaque classe, l'image au plus grand score. Vérifier avec `.shape`.
- **Une proportion sur des tenseurs** : `(pred == labels).float().mean().item()` (booléens -> 0/1 -> moyenne -> `float` Python).
- **Méthodes du tenseur, pas fonctions Python** : `(a - b).abs().max()` travaille sur tous les éléments ; `max(abs(t))` (fonctions de base de Python) parcourt les lignes une par une et plante (`Boolean value of Tensor ... is ambiguous`).
- **Tenseur <-> numpy** : `t.numpy()` (sur CPU, sans gradient : sous `torch.no_grad()`, sinon `Can't call numpy() on Tensor that requires grad`), `torch.from_numpy(a)` pour revenir. Un tableau numpy n'a pas de `.numpy()`.
- **`nn.Parameter`, `register_buffer` ou simple attribut** : paramètre = appris par l'optimiseur ; buffer = fait partie du modèle sans être appris (`mean`/`std`, statistiques de BatchNorm) : il suit `.to("cuda")`, est sauvegardé dans le `state_dict` et écrit dans l'ONNX ; simple attribut = ni l'un ni l'autre (un tenseur resterait sur CPU).
- **`eval()` sur le module le plus extérieur** : un module neuf est en mode `train`. `NormalizedModel(model).eval()` passe l'enveloppe **et** tout ce qu'elle contient en `eval` ; `model.eval()` puis `NormalizedModel(model)` laisse l'enveloppe en `train`.
- **BatchNorm en `train` ou en `eval`** : les poids (gamma, beta) sont les mêmes ; seules la moyenne et la variance utilisées changent : celles du lot en cours (`train`) ou celles apprises, figées (`eval`). En `train`, la prédiction d'une image dépend des autres images du lot.

## Lightning

- **`lightning` et non `pytorch_lightning`** : l'image contient les deux paquets (le même framework sous deux noms). Utiliser `import lightning as L` partout ; un callback de l'un est refusé par le `Trainer` de l'autre. Un exemple en ligne en `pl.` se convertit en `L.`.
- **Le principe** : on n'écrit plus la boucle, seulement ce qu'on fait sur un lot, dans des méthodes aux noms imposés. Le `Trainer` les appelle dans cet ordre : `setup("fit")` -> `configure_optimizers()` -> à chaque époque, `training_step` sur chaque lot de train (puis lui-même `zero_grad`, `backward`, `step`) -> `validation_step` sur chaque lot de val (en `eval` et `no_grad`) -> `on_validation_epoch_end` -> callbacks.
- **Les signatures sont un contrat** : `setup(self, stage)`, `training_step(self, batch, batch_idx)`... gardent tous leurs paramètres, même inutilisés, car le `Trainer` les passe ; sinon `TypeError`. `batch` = ce que donne le `DataLoader` (`images, labels = batch`, déjà sur le GPU) ; `batch_idx` = numéro du lot dans l'époque ; `stage` = `"fit"`, `"validate"`, `"test"`.
- **`setup` plutôt que `__init__`** pour créer les datasets : `__init__` ne range que les paramètres (une fois, dans le processus principal) ; `setup` est appelée dans chaque processus (un par GPU en DDP).
- **`training_step` doit `return loss`** : sans `return`, Lightning saute `backward` et `step` **sans erreur** ; l'entraînement tourne, affiche des pertes, et les poids ne bougent pas. `validation_step` ne renvoie rien.
- **Où va quoi dans un `LightningModule`** : `__init__` crée modèle, perte et métriques (en attributs de `self`, pour qu'ils suivent le modèle sur le GPU) ; l'optimiseur se crée **uniquement** dans `configure_optimizers` (avec `self.parameters()`), pas dans `__init__`. Pas de `.to(device)` nulle part. `self(x)` appelle `forward`.
- **`self.save_hyperparameters()`** : range les arguments de `__init__` dans `self.hparams` (`self.hparams.lr`) et les écrit dans le `.ckpt`, pour recréer le modèle à l'identique depuis le fichier. Inutile de faire `self.lr = lr`.
- **`self.log("nom", valeur)`** remplace `print` et les `total_loss += ...` : `on_epoch=True` = moyenne sur l'époque, `on_step=True` = une valeur par lot, `prog_bar=True` = dans la barre de progression. Le nom est celui que surveillent les callbacks (`monitor=`), à l'identique.
- **`torchmetrics`** : une métrique garde des compteurs internes. `update(preds, labels)` ajoute un lot, `compute()` calcule sur tout ce qui a été accumulé, `reset()` remet à zéro. `self.log("val_acc", self.val_acc)` (l'**objet**) : Lightning appelle `compute` et `reset` en fin d'époque. `self.log("val_acc", self.val_acc(preds, labels))` (un **nombre**) : la moyenne des valeurs par lot, fausse pour l'accuracy équilibrée quand un lot ne contient qu'une classe. Un vecteur (`average=None`) ne passe pas dans `self.log` : `compute` à la main dans `on_validation_epoch_end`, une valeur par classe. En multi-GPU, les compteurs de tous les GPU sont additionnés.
- **Accuracy avec `torchmetrics`** : `MulticlassAccuracy(average="micro")` = bonnes réponses / total ; `average="macro"` = moyenne des rappels (accuracy équilibrée) ; `MulticlassRecall(average=None)` = un rappel par classe. Une classe absente compte pour un rappel de 0 (et non `nan` comme au #3) : plus discret, donc plus piégeux avec `LIMIT_BATCHES`.
- **`ModelCheckpoint` et `EarlyStopping`** ne répondent pas à la même question : le premier choisit **quel modèle garder** (`monitor="val_balanced_acc", mode="max"`), le second **quand arrêter** (`monitor="val_loss", mode="min", patience=3`). `mode` est une chaîne : `"min"`, pas `min` (la fonction Python). `enable_version_counter=False` évite `best-v1.ckpt` au 2e lancement (le fichier est écrasé).
- **Sanity check** : avant la 1re époque, 2 lots de val pour vérifier que la validation ne plante pas. Ses métriques n'ont pas de sens (la val est rangée par classe : que des `car`).
- **`fast_dev_run=True`** : 1 lot de train et 1 lot de val, sans checkpoint ni logger. Vérifie que tout s'enchaîne, pas que le modèle apprend. Idéal dans un test, avec `accelerator="cpu"` et `pretrained=False`.
- **`trainer.validate(model, datamodule=..., ckpt_path=...)`** : réévalue un checkpoint et renvoie une liste avec un dictionnaire par loader de val (`res[0]["val_acc"]`). `ckpt_path="best"` après un `fit` ; sinon le chemin d'un fichier, `OUT_DIR / "best.ckpt"` (seul le nom entre guillemets). `verbose=False` coupe le tableau affiché.
- **Sans `logger` ni `dirpath`, Lightning écrit dans le dossier courant**, donc dans le dépôt (`lightning_logs/`) : toujours lui donner un dossier de `/work` (`CSVLogger(OUT_DIR)`).
- **Mémoire GPU : `nvidia-smi` montre la réserve, pas le besoin** : PyTorch garde la mémoire libérée en cache pour les lots suivants, donc `nvidia-smi` semble toujours plein. La vraie mesure, le pic occupé par les tenseurs : `torch.cuda.max_memory_allocated() / 1e9` (en Go), à afficher en fin d'entraînement.
- **`MisconfigurationException: No supported gpu backend found!`** avec `accelerator="gpu"` : le conteneur ne voit plus le GPU (même cause que l'erreur NVML, voir Docker). Lightning refuse de démarrer au lieu de tourner sur CPU en silence.
- **Précision mixte (`Trainer(precision="16-mixed")`)** : pendant l'**entraînement**, les calculs lourds (convolutions, produits de matrices) et les activations passent en 16 bits ; les **poids restent en 32 bits** (l'optimiseur met à jour une copie 32 bits, sinon les petites corrections seraient arrondies à zéro), comme la perte, le softmax, les sommes et la BatchNorm. La perte est multipliée avant `backward` (*loss scaling*) pour que les petits gradients ne disparaissent pas en 16 bits. But : aller plus vite, avec moins de mémoire, sans changer le score. Le `.ckpt` reste en 32 bits.
- **Quantification**, à ne pas confondre : **après** l'entraînement, pour l'inférence, les poids sont convertis pour de bon en moins de bits, le plus souvent en int8 (256 valeurs possibles par poids), et les calculs se font en entiers. But : un modèle plus petit et plus rapide, au prix d'une petite perte de score possible. En int8, il faut un étalonnage (*calibration*) sur quelques images pour choisir l'échelle. Au J4, TensorRT (DeepStream) le propose avec `network-mode` : FP32, FP16 (proche de la précision mixte, mais à l'inférence) ou INT8 (quantification, avec un fichier de calibration).

| | Précision mixte | Quantification |
|---|---|---|
| Quand | pendant l'entraînement | après, pour l'inférence |
| Poids | restent en 32 bits | convertis (int8 le plus souvent) |
| But | entraîner plus vite, moins de mémoire | modèle plus petit et plus rapide |
| Score | inchangé en principe | petite perte possible |

### LightningCLI (configurations YAML)

- **Le principe** : `LightningCLI` lit les paramètres de `__init__` (`LitClassifier`, `VehicleDataModule`) et du `Trainer`, et en fait des options réglables dans un YAML (sections `trainer:`, `model:`, `data:`) ou en ligne de commande (`--model.lr 0.0003`). Un objet complet (logger, callback) s'écrit `class_path` + `init_args`.
- **Les types de `__init__` sont obligatoires** (`lr: float`, `root: Path`) : les valeurs arrivent en texte, le type sert à les convertir et à les vérifier dès le lancement (`--model.lr abc` refusé avant de charger les données).
- **Empiler les configs** : `--config base.yaml --config essai_rapide.yaml`. Chacune écrase la précédente, la ligne de commande écrase tout. Une expérience = un petit YAML qui ne contient que ce qui change. Pièges : une **liste** (callbacks) est remplacée, pas complétée ; en changeant de `class_path`, les `init_args` de la base dont le nom existe aussi dans la nouvelle classe sont **gardés** (le `save_dir` du `CSVLogger` reste sur `MLFlowLogger`) : vérifier avec `--print_config`.
- **`--print_config`** : affiche la config finale (après empilement, avec les valeurs par défaut) sans rien lancer.
- **`config.yaml` dans `lightning_logs/version_<n>/`** : la config finale du run. Pour savoir dans 3 mois comment un modèle a été entraîné, et le relancer à l'identique : `--config .../version_<n>/config.yaml`.
- **`EarlyStopping` arrête sans prévenir** : aucun message. Si `max_epochs` est atteint, Lightning écrit `max_epochs=10 reached`. Un log qui s'arrête avant, sans ce message = arrêt anticipé (ou encore en cours : `ps aux | grep cli.py`).
- **Un nouveau run écrase `best.ckpt`** (`enable_version_counter: false`) : copier le checkpoint à garder avant de relancer avec le même `base.yaml`.
- **LightningCLI ou Hydra** : LightningCLI est intégré à Lightning, presque rien à écrire. Hydra (indépendant de Lightning) demande d'écrire son `train.py` (`@hydra.main`, `instantiate`), mais compose des groupes de configs (`model=resnet data=bdd`) et lance des **balayages** (*sweeps* : un run par combinaison d'hyperparamètres, `--multirun lr=1e-3,1e-4`). Balayage en grille (toutes les combinaisons), aléatoire, ou bayésien (Optuna choisit les essais suivants d'après les résultats).

### DDP (plusieurs GPU)

- **Lancer** : `--trainer.devices 2 --trainer.strategy ddp`. Un **processus par GPU**, qui exécute tout le script : les messages de démarrage s'affichent en double (`GLOBAL_RANK: 0` et `1`).
- **`batch_size` est par GPU** : 128 par GPU = **256 images par pas** (*batch effectif*), donc deux fois moins de pas par époque (211 au lieu de 422). Les gradients des deux GPU sont moyennés à chaque pas (*all-reduce*) : c'est pourquoi ce n'est pas tout à fait 2 fois plus rapide (16 s au lieu de 29 s).
- **`lr` et batch effectif** : règle empirique linéaire, lot x2 -> `lr` x2, souvent avec un *warmup*. Point de départ à vérifier par une expérience, pas une loi.
- **Métriques justes en DDP** : `torchmetrics` additionne les compteurs des GPU, puis calcule une fois (exactement le résultat sur 1 GPU). Un simple tenseur (`val_loss`) n'est synchronisé qu'avec `self.log(..., sync_dist=True)` ; sans, c'est la valeur d'un seul GPU. À mettre tout le temps (sans effet sur 1 GPU), surtout si un callback le surveille. Oubli **silencieux** au #5 : pas d'erreur, juste une `val_loss` calculée sur la moitié de la val. `sync_dist` fait une moyenne des moyennes ; `torchmetrics.MeanMetric` (`update(loss, weight=len(labels))`, puis `self.log` de l'objet) donne la moyenne exacte.
- **DDP n'est pas un mode qui reste** : c'est une option de la commande. `base.yaml` a `devices: 1` ; sans `--trainer.devices 2`, on est sur 1 GPU. Preuve dans le log : `Initializing distributed: GLOBAL_RANK: 0, MEMBER: 1/2`.
- **Le code ajouté à la main tourne dans chaque processus** : Lightning n'écrit dans le logger que depuis le rang 0, mais un export ou un envoi fait soi-même (après `fit`, dans un callback) doit être protégé par `if trainer.is_global_zero:`. Sur les autres rangs, le logger est factice (pas de vrai `run_id`).
- **DDP change l'entraînement, pas seulement sa vitesse** : lot effectif x2 et deux fois moins de pas. Le bon essai " 2 GPU " est donc avec `lr` x2.

## ONNX

- **Un fichier ONNX = le graphe de calcul + les poids**, sans Python ni PyTorch : DeepStream, TensorRT ou `onnxruntime` l'exécutent. Le fichier **est** le produit : c'est pour ça que `export_onnx` écrit un chemin au lieu de renvoyer un objet.
- **L'export trace un exemple** : `torch.onnx.export(model, example, path, ...)` fait passer `example` dans le modèle et enregistre les opérations. Les valeurs de l'exemple n'importent pas (`torch.rand`), sa **forme** fige celle du fichier.
- **Les arguments** : `input_names` / `output_names` (les noms pour appeler le modèle, `{"input": ...}`) ; `dynamic_axes={"input": {0: "batch"}, ...}` (dimension 0 libre, sinon lot de 1 seulement) ; `opset_version=17` (version des opérations ONNX, que le lecteur doit connaître) ; `dynamo=False` (l'exporteur classique, celui qui comprend `dynamic_axes`). Modèle en `eval()` avant.
- **La normalisation dans le fichier** (`NormalizedModel`) : DeepStream n'a qu'un facteur d'échelle (`net-scale-factor`) pour les 3 canaux, il ne sait pas diviser par un écart-type par canal. Le fichier reçoit des images en 0...1 ; DeepStream divise juste par 255. Pour comparer avec un DataLoader qui normalise : défaire avec `images * std + mean` (`std`, `mean` en forme `(1, 3, 1, 1)`).
- **`onnxruntime`** : `session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])`, puis `session.run(None, {"input": images})[0]` (une liste, une sortie par nom). Des tableaux numpy en `float32`, pas des tenseurs. En production, créer la session **une fois** et appeler `run` en boucle : charger le fichier coûte du temps.
- **Vérifier un export** : écart maximal des logits (~ 1e-5 : arrondis `float32`, opérations dans un autre ordre, normal), part de classes identiques (100 %), même accuracy. Sur de vraies images de val **tirées au hasard** (la val est rangée par classe) avec le vrai modèle, en plus du test sur images aléatoires et modèle non entraîné. `onnx.checker.check_model(onnx.load(path))` vérifie que le fichier est valide.
- **Le graphe ONNX** : des **nœuds** (une opération chacun) reliés par les **noms** des tenseurs qu'ils lisent et écrivent. `graph.output` n'est pas un nœud : c'est la liste des sorties déclarées (nom, type, forme) ; `graph.output[0].name` = `"logits"`.
- **Ajouter une couche sans PyTorch** : `graph.node.append(onnx.helper.make_node("Softmax", inputs=["logits"], outputs=["probs"], axis=1))`, puis `del graph.output[:]` et `graph.output.append(onnx.helper.make_tensor_value_info("probs", onnx.TensorProto.FLOAT, ["batch", 5]))`. `inputs` est une **liste** (un texte seul serait lu lettre par lettre). `"logits"` reste dans le graphe, comme résultat intermédiaire.
- **Softmax** : `p_i = exp(z_i) / sum exp(z_j)`. Logits (-inf...+inf, échelle propre au modèle) -> probabilités (0...1, somme 1). Elle ne change pas la classe prédite (même `argmax`). Indispensable pour DeepStream, qui compare la plus grande sortie à `classifier-threshold` sans appliquer de softmax.

## MLflow

- **Le vocabulaire** : une **expérience** regroupe des **runs** comparables (`vehicle_classifier`) ; un run = un entraînement. **Paramètre** = un réglage, une seule valeur par run (`lr`) ; **métrique** = un résultat, une valeur par époque, donc une courbe (`val_loss`) ; **artefact** = un fichier (`config.yaml`, le modèle ONNX). Métriques et paramètres sont dans *Overview*, les courbes dans *Model metrics*, les fichiers dans *Artifacts*.
- **Deux façons d'écrire dans un run** : `mlflow.log_metric("loss", 0.5)` dans un `with mlflow.start_run():` (le run " actif ") ; ou `client = mlflow.MlflowClient()` puis `client.log_metric(run_id, "loss", 0.5)`, le `run_id` toujours en premier. Avec Lightning, le run est créé par `MLFlowLogger` : `trainer.logger.experiment` est un client, `trainer.logger.run_id` son numéro. `log_artifact` veut un chemin en texte (`str(path)`), `log_metric` un `float` (pas un tenseur).
- **`MLFlowLogger` dans le YAML** : `class_path: lightning.pytorch.loggers.MLFlowLogger`, `experiment_name`, `tracking_uri: http://mlflow:5000` ; le nom du run en ligne de commande (`--trainer.logger.init_args.run_name reference`), un nom différent par run. `self.log` devient `log_metric`, `save_hyperparameters` devient `log_param` : aucun changement dans `LitClassifier`.
- **Ce que le logger n'envoie pas** : `best.ckpt` reste dans le `dirpath` de `ModelCheckpoint`, et chaque run l'écrase. D'où l'export ONNX juste après `fit`, dans le même processus (`log_onnx`) : chaque run garde son modèle, relié à sa config et à son score.
- **Où sont les runs** : `mlflow server --backend-store-uri sqlite:///.../mlflow.db` (expériences, paramètres, métriques) et `--artifacts-destination .../artifacts` (les fichiers), dans `${WORK_HOST_DIR}/mlflow` sur le serveur. `docker compose down` ne les efface pas. `artifact_location='mlflow-artifacts:/...'` : les fichiers passent par le serveur, `train` ne les écrit pas lui-même.
- **L'interface ne se rafraîchit pas seule** : `F5`, et choisir l'expérience dans la colonne de gauche (`Default` par défaut). Le lien affiché par Python (`http://mlflow:5000/#/...`) ne marche pas sur le PC : garder l'adresse de l'onglet et changer seulement la fin (`#/experiments/1`).
- **Voir des courbes** : expérience -> cocher les runs -> vue **Chart** (une carte par métrique, une courbe par run). La page *Compare* (*Parallel Coordinates*) ne montre que la **dernière** valeur. Bouton *Columns* : ajouter une métrique en colonne du tableau des runs.
- **Dernière époque != meilleure époque** : l'interface affiche la dernière valeur de chaque métrique, alors que le modèle exporté est la meilleure époque (`EarlyStopping` coupe 3 époques après le meilleur `val_loss`). Comparer deux runs sur la dernière époque peut tromper (au #6 : `motor` +31 pts au lieu de +19). Les valeurs de la meilleure époque se relisent dans l'historique : `client.get_metric_history(run_id, nom)` donne une liste de `(step, valeur)` ; toutes les métriques de val d'une époque ont le même `step`.
- **Model Registry** : un catalogue de modèles versionnés. Il faut un " modèle MLflow " (`mlflow.onnx.log_model(onnx.load(path), artifact_path=..., registered_model_name="vehicle_classifier")`, dans `with mlflow.start_run(run_id=run_id):`), pas un simple fichier (`log_artifact`). Une version du registre est un **pointeur** vers le dossier du run, pas une copie. `registered_model_name` crée une version **à chaque run**, essais compris.
- **Alias** : un nom qui désigne **une seule** version (`champion`) ; le poser ailleurs le retire de l'ancienne. `client.set_registered_model_alias("vehicle_classifier", "champion", version=2)`, ou dans l'interface (*Models* -> version -> *Aliases*). On charge ensuite `models:/vehicle_classifier@champion` sans connaître le run : `mlflow.artifacts.download_artifacts(artifact_uri="models:/vehicle_classifier@champion", dst_path=...)` renvoie le dossier téléchargé (un **texte**), qui contient `MLmodel` et `model.onnx`. Les *stages* (`current_stage`, *Staging*/*Production*) sont l'ancien système, à ignorer ; les **tags** sont des étiquettes libres, plusieurs par version.

### Comparer des runs

- **Perte pondérée** : `nn.CrossEntropyLoss(weight=torch.tensor(poids))`, poids = `N / (K x n_classe)`. Elle change le **coût** des erreurs (gradient plus fort pour les classes rares), pas les données ni les images vues (au contraire du suréchantillonnage, `WeightedRandomSampler`). `weight` est un buffer : il suit le modèle sur le GPU, pas de `.to(device)`.
- **`val_loss` n'est pas comparable entre un run pondéré et un run non pondéré** : la même perte pondérée sert en validation. Comparer `val_balanced_acc`, `val_acc` et les rappels par classe.
- **Choisir un modèle dépend de l'usage** : compter des véhicules (surtout des voitures) -> `val_acc` ; repérer les motos ou traiter toutes les classes à égalité -> `val_balanced_acc` et le rappel de la classe visée.
- **Un écart est-il réel ?** Un seul run par réglage ne suffit pas : relancer avec plusieurs graines (`seed_everything`), puis comparer les moyennes. L'écart n'est significatif que s'il dépasse nettement le bruit : environ 2 fois son incertitude sigma x sqrt(2/n) (sigma l'écart-type des scores, n le nombre de graines ; plutôt 2,8 fois avec 3 graines). Sur une classe rare, 1 point de rappel = quelques images.
- **Lire une courbe de `val_loss`** : elle remonte à la fin de tous les runs = début du surapprentissage (ce que coupe `EarlyStopping`). Un `lr` trop grand se voit plutôt en dents de scie et par un minimum plus haut ; le signe direct est une `train_loss` qui oscille.

## GStreamer et DeepStream

- **Un pipeline GStreamer** = des **éléments** reliés par `!` : `gst-launch-1.0 videotestsrc num-buffers=60 ! videoconvert ! fakesink`. Une propriété s'écrit `nom=valeur` après l'élément. `fakesink` jette les images (tester sans écran ni fichier). `gst-inspect-1.0 <élément>` : ses propriétés et ses formats ; `gst-inspect-1.0 | grep nv` : les éléments DeepStream.
- **Les caps** : le format échangé entre deux éléments (type, taille, cadence, format des pixels, mémoire). Chaque pad annonce ce qu'il accepte et GStreamer **négocie** ; un filtre de caps (`"video/x-raw(memory:NVMM),format=RGBA"`) impose le choix. Pas de format commun -> `not-negotiated`. Voir les caps choisies : `gst-launch-1.0 -v ... 2>&1 | grep "caps ="`.
- **`memory:NVMM`** : l'image reste sur le GPU, du décodeur (`nvv4l2decoder`) à l'encodeur (`nvv4l2h264enc`), sans copie vers le CPU.
- **Les résultats ne sont pas dans l'image** : `nvinfer` remplit des **métadonnées** attachées au lot (boîtes, classes) sans toucher aux pixels (mêmes caps en entrée et en sortie). `nvdsosd` les dessine, une fois, à la fin ; sans lui, on garde les résultats sans dessiner.
- **Détecteur primaire ou classifieur secondaire** : la commande ne le dit pas, c'est la config de `nvinfer` (`config-file-path`). `process-mode=1` = primaire (PGIE, image entière), `2` = secondaire (SGIE, sur les objets d'un autre `nvinfer`, `operate-on-gie-id`). Un détecteur donne la boîte **et** sa classe (`road_sign`) ; le SGIE précise la classe.
- **Les exemples NVIDIA** sont dans l'image : `/opt/nvidia/deepstream/deepstream/samples/` (`configs/deepstream-app/`, `models/Primary_Detector/`). Le détecteur TrafficCamNet : `car`, `bicycle`, `person`, `road_sign`.
- **Le 1er lancement d'un modèle est long** : TensorRT construit le moteur (1 à 3 minutes). Les dizaines de `GStreamer-WARNING ... Failed to load plugin` au 1er lancement sont sans importance.
- **Les valeurs codées de `deepstream-app`** : beaucoup de clés attendent un numéro, pas un mot (`type=3` pour un fichier, pas `type=fichier`) ; le commentaire de la config donne la correspondance. `uri=file:///work/...` : le chemin **dans le conteneur** (`/work`, pas `~/trafic_work`), sans espace en fin de ligne.
- **`[streammux]` `width`/`height` = la taille de la vidéo** (1280 x 720) : sinon les images sont redimensionnées (et étirées, `enable-padding=0`) avant le détecteur, sans aucune erreur.
- **Pas de `**PERF:`** : un extrait de 15 s est traité en moins d'une seconde, et `perf-measurement-interval-sec` n'accepte que des secondes entières. Mesurer en boucle (`[tests]` `file-loop=1`, `Ctrl+C`) avec `[sink0]` `type=1` (fakesink) : avec la sortie MP4, l'encodage est compté aussi. Lire la moyenne entre parenthèses.
- **Changer de tracker** : seulement `ll-config-file` (`config_tracker_IOU.yml`, `NvSORT`, `NvDCF_perf`, `NvDCF_accuracy`) ; la bibliothèque est la même. `NvDCF_accuracy` demande un modèle de ré-identification absent de l'image (et entraîné sur des piétons).
- **Les couleurs des boîtes** viennent de `[primary-gie]` `bbox-border-color<n>` (n = la classe du détecteur) : `road_sign` (3) en vert.
- **Traduire le prétraitement** : `entrée = net-scale-factor x (pixel - offsets)`. `ToTensor` -> `net-scale-factor=0.00392156862745098` (en décimal, pas `1/255`) ; `.convert("RGB")` -> `model-color-format=0` ; `Resize((224, 224))` -> `maintain-aspect-ratio=0` ; normalisation déjà dans l'ONNX -> pas d'`offsets`. Le fichier des classes d'un classifieur : **une** ligne, `car;truck;bus;motor;bike`, sans guillemets ni espaces.
- **`operate-on-class-ids`** : les classes du **détecteur** à faire classer (`0;1` = car, bicycle). Un classifieur doit toujours répondre une de ses classes : un piéton classé deviendrait `bike`.
- **Aucune 2e étiquette** : `classifier-threshold=0` pour voir si le classifieur tourne. Pour savoir si l'erreur vient du modèle ou de DeepStream : le même ONNX avec `run_onnx` sur des découpes de val préparées " comme DeepStream " (RGB, étiré, `/ 255`), en changeant une seule chose à la fois. Le seuil s'applique après le modèle : pas de moteur à reconstruire.
- **Le moteur en cache** : `model-engine-file` (son nom est dans le log, `...onnx_b16_gpu0_fp16.engine`) ; le log dit alors `deserialized trt engine`. Il dépend du GPU, de TensorRT, du `batch-size` et du `network-mode` : un changement -> un autre moteur. Il appartient à root : le renommer ou le supprimer depuis le conteneur `deepstream`.
- **Le moteur en cache ne suit pas l'ONNX** : `nvinfer` charge `model-engine-file` s'il existe, sans vérifier qu'il vient de l'ONNX actuel. Nouveau champion -> l'ancien modèle tourne encore, sans message. Ranger ONNX et moteur dans un dossier par version, ou supprimer le moteur quand la version change.
- **Générer une config plutôt que la modifier à la main** : partir de `app.txt` et ne changer que quelques clés, section par section (`set_option`) ; une clé absente doit lever une erreur, pas être ajoutée ni ignorée.
- **`time docker compose exec ...`** : seule la ligne `real` compte ; `user` et `sys` mesurent le client `docker compose`, qui attend.

## Tests (pytest)

- **Fixture** : une fonction marquée `@pytest.fixture` qui prépare quelque chose pour un test (un dossier, des fausses données). Le test la demande **par le nom de son paramètre** (`def test_x(fake_crops):`) ; pytest l'exécute avant le test et passe ce qu'elle renvoie. On n'appelle jamais une fixture soi-même : `fake_crops(...)` plante, `fake_crops` est déjà le résultat.
- **Une fixture peut en demander d'autres**, de la même façon : `def fake_crops(tmp_path):` reçoit `tmp_path`.
- **Fixtures fournies par pytest**, reconnues à leur nom exact : `tmp_path` (un dossier vide, neuf pour chaque test), `capsys` (ce qu'affiche `print`), `monkeypatch` (modifier une constante le temps du test). Liste complète : `pytest --fixtures`.
- **Tester sur de fausses données** créées par une fixture : le test ne dépend pas de `/work`, tourne en une seconde et donne toujours le même résultat.
- **`conftest.py`** : pytest le lit tout seul avant les tests ; une fixture définie dedans sert à tous les fichiers de tests du dossier, sans import. On y met les fixtures partagées (`fake_crops`, utilisée par `test_data.py` et `test_lit.py`).
