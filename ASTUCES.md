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
- **Docker n'existe pas dans le conteneur** : les commandes `docker compose` se tapent dans un terminal SSH sur le serveur.
- **Un seul VS Code suffit** : dans la fenêtre du Dev Container, `Ctrl+Shift+P` -> *Terminal: Create New Integrated Terminal (Local)* (ou la flèche v à côté du **+** du panneau Terminal -> *New Terminal (Local)*) ouvre un terminal sur le PC, puis `ssh identifiant@serveur` -> on est sur le serveur, à côté du terminal du conteneur.

## Réseau

- **MLflow s'ouvre sur `localhost`** : VS Code fait passer le port dans le tunnel SSH. Le navigateur du PC parle à `localhost:5000`, c'est le MLflow du serveur qui répond.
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

## Git

- **`.env` n'est jamais commité** : il contient les valeurs propres à la machine. `.env.example` sert de modèle.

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
- Insérer des valeurs dans un texte : `f"{stem}_{n}.jpg"`. Compter les fichiers d'un dossier : `len(list(dossier.iterdir()))`.

## Données

- **Découper les splits par image (ou par vidéo), jamais par objet** : deux découpes d'une même photo dans train et val = fuite, score trop optimiste.
- **Trois splits** : train pour apprendre, val pour régler, test jamais regardé avant la note finale. Le test garde la répartition réelle des classes ; le plafond (`MAX_PER_CLASS`) ne s'applique qu'à train et val.
- **Comparer deux comptages qui doivent concorder** (CSV <-> dossiers) : c'est ainsi qu'un `KEEP_TRUNCATED = False` oublié s'est vu.
- **Déséquilibre** : 64 `car` pour 1 `bus` ; un modèle qui répond toujours " car " aurait 93 % de précision globale. Regarder le F1-score par classe.
