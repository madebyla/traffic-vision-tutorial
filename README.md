# Traffic Vision Tutorial

Projet d'apprentissage de **FFmpeg**, **PyTorch Lightning**, **MLflow** et **DeepStream** : des vidéos dashcam BDD100K passent par un détecteur NVIDIA puis par un classifieur de type de véhicule (`car`, `truck`, `bus`, `motor`, `bike`), pour produire des vidéos annotées et un comptage par type.

![Démo : à gauche la vidéo brute, à droite le détecteur, le suivi et mon classifieur](demo.gif)

## Architecture

Trois conteneurs, décrits dans [docker-compose.yml](docker-compose.yml) :

| Conteneur | Rôle |
|---|---|
| `train` | FFmpeg, entraînement Lightning, export ONNX. C'est là qu'on travaille. |
| `mlflow` | Enregistre les expériences (interface web) |
| `deepstream` | Pipeline vidéo (J4), démarre avec `docker compose --profile deepstream up -d deepstream` |

Les dossiers des conteneurs sont des dossiers du serveur (volumes) : c'est le même dossier vu sous deux noms, pas une copie.

| Dans le conteneur | Sur le serveur | Contenu |
|---|---|---|
| `/workspace` | `~/traffic-vision-tutorial` | le code (ce dépôt) |
| `/work` | `~/trafic_work` (`WORK_HOST_DIR` du `.env`) | tout ce qu'on produit : extraits vidéo, images, modèles, MLflow |
| `/datasets/bdd100k` | le NAS | le dataset, en lecture seule |

Le code et les sorties sont séparés : les sorties pèsent des Go et ne doivent jamais aller dans Git, et des dizaines de milliers de fichiers dans le dépôt ralentiraient VS Code. Pour voir `/work` dans VS Code : *File -> Add Folder to Workspace...* -> `/work`.

## Mise en route

Tout tourne sur un serveur Linux avec GPU : le PC ne sert qu'à afficher VS Code.

```
PC (VS Code)  --SSH-->  serveur GPU       -->  conteneur train
                        Docker, dépôt,          Python, FFmpeg,
                        NAS, GPU                le code
```

### 0. Se connecter au serveur depuis VS Code

Une seule fois : installer dans VS Code les extensions **Remote - SSH** et **Dev Containers** (Microsoft).

Ensuite : bouton `><` en bas à gauche -> **Connect to Host...** -> ton serveur (la première fois : **Add New SSH Host** -> `ssh identifiant@serveur`). Ouvrir un terminal (*Terminal -> New Terminal*) : il est sur le serveur. Les commandes des étapes 1 et 2 se tapent dans ce terminal.

### 1. Récupérer le dépôt

Cloner le dépôt :

```bash
git clone https://github.com/madebyla/traffic-vision-tutorial.git
cd traffic-vision-tutorial
```


### 2. Configurer et démarrer

Créer le fichier `.env` (une seule fois) :

```bash
cp .env.example .env
id -u    # ton UID
id -g    # ton GID
```

Ouvrir `.env` et :
- remplacer `HOST_UID` et `HOST_GID` par les deux nombres affichés ;
- vérifier que les GPU `GPU_A` / `GPU_B` sont libres (`nvidia-smi`).

Créer le dossier de travail (sinon Docker le crée au nom de root et tu ne pourras pas y écrire) :

```bash
mkdir -p ~/trafic_work/mlflow
```

Puis construire, démarrer et vérifier :

```bash
docker compose build
docker compose up -d
docker compose exec train python scripts/check_env.py
```

La vérification doit afficher 5 OK.

### 3. Travailler dans le conteneur avec VS Code

1. VS Code connecté au serveur : *File -> Open Folder* -> le dossier `traffic-vision-tutorial`.
2. Bouton `><` en bas à gauche -> **Reopen in Container**.

En bas à gauche s'affiche alors `Dev Container: traffic-vision-tutorial`. Le terminal de VS Code est dans le conteneur `train`, dans `/workspace` (= le dossier du dépôt sur le serveur : une modification d'un côté est visible de l'autre).

Dans le conteneur, on code, on lance `python` / `pytest` / `ffmpeg` et on fait ses `git commit` / `git push`. Les commandes `docker compose` se tapent en dehors, dans un terminal SSH sur le serveur.

Interface MLflow : onglet *Ports* de VS Code -> lien du port 5000, qui s'ouvre dans le navigateur du PC.

Pour revenir sur le serveur hors conteneur : `><` -> **Reopen Folder in SSH**.

## Commandes

| Commande | Effet |
|---|---|
| `docker compose up -d` | démarre les conteneurs du projet |
| `docker compose down` | arrête les conteneurs du projet |
| `docker compose exec train bash` | ouvre un terminal dans le conteneur `train` |
| `docker compose exec train python scripts/check_env.py` | vérifie l'environnement |
| `docker compose exec train pytest` | lance les tests |

Dans le terminal de VS Code (Dev Container), on est déjà dans `train` : taper directement `python scripts/check_env.py` ou `pytest`.

Scripts FFmpeg (dans le Dev Container) :

| Commande | Effet |
|---|---|
| `python scripts/ffmpeg/prepare_clips.py` | 10 extraits de 15 s du split test (H.264, 1280 x 720, 30 i/s, NVENC) dans `/work/clips`, pour DeepStream |
| `python scripts/ffmpeg/benchmark.py <video>` | compare `libx264` et NVENC (temps, taille, vitesse, SSIM) -> `/work/ffmpeg/benchmark/benchmark.csv` |

Scripts de données (dans le Dev Container, à lancer dans cet ordre) :

| Commande | Effet |
|---|---|
| `python scripts/data/build_csv.py` | annotations BDD100K -> `/work/data/vehicles.csv` (un véhicule par ligne, filtres, splits train / val / test) |
| `python scripts/data/crop_vehicles.py` | une image par véhicule dans `/work/data/crops/<split>/<classe>/` (marge de 10 %, 20 000 au plus par classe en train et val) |

Entraînement (dans le Dev Container) :

| Commande | Effet |
|---|---|
| `pytest -v` | tests (`Dataset`, entraînement éclair Lightning, export ONNX, sur de fausses images) |
| `python scripts/pytorch/train.py` | fine-tuning d'un ResNet-18 avec une boucle PyTorch écrite à la main, 1 GPU -> `/work/models/pytorch/best.pt` |
| `python scripts/lightning/train.py` | le même fine-tuning avec Lightning (arrêt anticipé, précision réglée par `PRECISION`) -> `/work/models/lightning/best.ckpt`, métriques dans `lightning_logs/version_<n>/metrics.csv` |
| `python scripts/lightning/cli.py fit --config configs/base.yaml` | le même entraînement, réglé par un YAML (`LightningCLI`) -> `/work/models/cli/best.ckpt` et `lightning_logs/version_<n>/config.yaml` |
| `... --config configs/base.yaml --config configs/essai_rapide.yaml` | essai rapide : les YAML s'empilent, chacun écrase le précédent |
| `... --config configs/base.yaml --print_config` | affiche la config finale sans rien lancer |
| `... --config configs/base.yaml --trainer.devices 2 --trainer.strategy ddp` | entraînement sur 2 GPU (une option en ligne de commande écrase les YAML) |
| `python scripts/onnx/export.py` | exporte `/work/models/cli/best.ckpt` en ONNX (normalisation incluse) -> `/work/models/onnx/vehicle_classifier.onnx`, et le compare à PyTorch sur 256 images de val |

Suivi d'expériences MLflow (dans le Dev Container ; interface sur le PC : onglet *Ports* de VS Code, port 5000) :

| Commande | Effet |
|---|---|
| `python -c "import mlflow; print(mlflow.search_experiments())"` | vérifie que le conteneur `train` joint le serveur MLflow |
| `python scripts/lightning/cli.py fit --config configs/base.yaml --config configs/mlflow.yaml --trainer.logger.init_args.run_name reference` | entraînement enregistré dans MLflow (expérience `vehicle_classifier`) : paramètres, métriques, `config.yaml`, modèle ONNX et `best_val_balanced_acc` |
| `... --config configs/base.yaml --config configs/mlflow.yaml --config configs/poids_classes.yaml --trainer.logger.init_args.run_name ponderation` | la même expérience avec la perte pondérée par classe |
| `python scripts/mlflow/class_weights.py` | nombre d'images par classe et poids à recopier dans `configs/poids_classes.yaml` |

DeepStream (`prepare_onnx.py` dans le Dev Container ; le reste dans le terminal SSH du serveur) :

| Commande | Effet |
|---|---|
| `python scripts/deepstream/prepare_onnx.py` | télécharge le modèle `champion` de MLflow, ajoute la softmax -> `/work/models/deepstream/vehicle_classifier.onnx` |
| `docker compose --profile deepstream up -d deepstream` | démarre le conteneur DeepStream (ajouter `--force-recreate` s'il a perdu les GPU) |
| `docker compose exec deepstream deepstream-app -c /workspace/configs/deepstream/app.txt` | détecteur + suivi + classifieur sur un extrait -> vidéo annotée dans `/work/deepstream` |
| `docker compose exec deepstream bash` | un shell dans le conteneur, pour `gst-launch-1.0` et `gst-inspect-1.0` (`exit` pour sortir) |

La démo, en une commande (terminal SSH du serveur, dossier du dépôt ; le chemin de l'extrait est celui vu des conteneurs) :

| Commande | Effet |
|---|---|
| `bash scripts/demo/demo.sh /work/clips/<extrait>.mp4` | champion MLflow -> ONNX -> DeepStream -> vidéo brute et annotée côte à côte -> `/work/demo/<extrait>/demo.mp4` (sur le serveur : `~/trafic_work/demo/...`) |

```mermaid
flowchart LR
    A[BDD100K<br/><i>images + annotations</i>] --> B[découpes des véhicules<br/><i>#2</i>]
    B --> C[entraînement Lightning<br/><i>#3 à #5</i>]
    C --> D[MLflow<br/><i>runs, alias champion, #6</i>]
    D --> E[ONNX + softmax<br/><i>prepare_onnx.py</i>]
    V[extrait vidéo<br/><i>#1</i>] --> F[DeepStream<br/><i>détecteur, suivi, classifieur, #7</i>]
    E --> F
    F --> G[FFmpeg<br/><i>brut / annoté + titre, #8</i>]
    V --> G
    G --> H[demo.mp4]
```

Les poids pré-entraînés de `torchvision` sont lus dans `/work/torch/hub/checkpoints` (`TORCH_HOME`). Le serveur ne peut pas les télécharger : les récupérer sur le PC (voir [scripts/pytorch/EXERCICES.md](scripts/pytorch/EXERCICES.md), exercice 0).

La machine est partagée : `docker compose down` n'arrête que les conteneurs de ce projet. Ne jamais redémarrer Docker ni toucher aux conteneurs des autres.

## Ce que j'ai appris

Les petites astuces au fil de l'eau sont dans [ASTUCES.md](ASTUCES.md).

### J1 : FFmpeg et données

**FFmpeg** (détail dans [scripts/ffmpeg/EXERCICES.md](scripts/ffmpeg/EXERCICES.md)) :
- Une commande se lit `ffmpeg [options entrée] -i entrée [options sortie] sortie` : la position d'une option change son sens.
- Les vidéos BDD100K sont pleines de pièges : stockées en portrait avec une indication de rotation, cadence irrégulière (téléphones), images B. FFmpeg tourne l'image tout seul quand il décode, mais il faut **toujours forcer la cadence** (`-r 30` ou `fps=30`) en réencodant, sinon il duplique des images (x2 en sortie simple, x640 dans une mosaïque).
- Une vidéo stocke peu d'images complètes (I) et surtout des différences avec les images voisines (P, B) : c'est pourquoi `-c copy` est quasi instantané mais ne coupe que sur une image clé ; réencoder est précis mais coûte du calcul.
- `-filter_complex` relie plusieurs entrées par des étiquettes (`[0:v]...[a]`), par exemple pour une mosaïque `xstack`.
- Le GPU a des puces dédiées à la vidéo (NVENC / NVDEC), séparées des cœurs de calcul. NVENC est 2 fois plus rapide que `libx264` ici, avec le fichier le plus léger et une qualité proche (SSIM 0,965 contre 0,981), et surtout il libère le CPU (14 fois moins de calcul) : le bon choix sur une machine partagée.
- Une mesure qui donne la même note à tout le monde est suspecte : la tester sur un cas dont on connaît la réponse (un encodage sans perte doit avoir un SSIM de 1).

**Données** (détail dans [scripts/data/EXERCICES.md](scripts/data/EXERCICES.md)) :
- BDD100K n'a que deux splits annotés : notre val est prélevé dans le train (10 %), et le val de BDD100K devient notre test, jamais regardé pendant les réglages.
- Les splits se tirent **par image**, pas par véhicule : deux découpes d'une même photo dans train et val fausseraient le score de val.
- Filtres : boîtes d'au moins 32 pixels (le filtre qui retire le plus, la moitié des véhicules) ; on garde les véhicules cachés ou coupés, car le classifieur en verra en vrai.
- Le jeu est très déséquilibré (64 `car` pour 1 `bus`, 184 pour 1 `motor` en train) : on plafonne `car` et `truck` à 20 000 en train et val, mais pas en test, qui doit garder la répartition réelle. Il faudra juger le modèle classe par classe.
- Résultat : environ 54 000 découpes en train, 24 000 en val et 55 000 en test (le test, non plafonné, est plus gros que le train à cause des voitures).
- Comparer deux comptages qui doivent concorder (CSV et dossiers) a révélé un filtre resté actif par erreur.

### J2 : PyTorch, puis Lightning

**PyTorch pur** (détail dans [scripts/pytorch/EXERCICES.md](scripts/pytorch/EXERCICES.md)) :
- Un `Dataset` dresse la liste des fichiers et ouvre chaque image à la demande ; le `DataLoader` en fait des lots mélangés, préparés en parallèle.
- Le prétraitement doit être identique à l'entraînement et à l'inférence (normalisation ImageNet, redimensionnement étiré comme DeepStream, ordre RGB) : une erreur d'ordre des couleurs ne plante pas, elle dégrade le score en silence.
- Une boucle d'entraînement tient en 5 étapes : envoyer sur le GPU, prédire, calculer la perte, `zero_grad` + `backward`, `step`. En évaluation : `model.eval()` et `torch.no_grad()`.
- Le meilleur modèle se choisit sur l'accuracy équilibrée : sur val, répondre toujours " car " donnerait 84 % d'accuracy mais 20 % d'accuracy équilibrée.
- Score de référence (ResNet-18 pré-entraîné, 5 époques de 45 s sur 1 GPU) : accuracy 89,2 %, accuracy équilibrée 79,1 % sur val. Points faibles : `motor` (61,5 %, confondu avec `bike`) et `bus` (66,6 %, confondu avec `truck`), les classes les plus rares.

**Lightning** (détail dans [scripts/lightning/EXERCICES.md](scripts/lightning/EXERCICES.md)) :
- On n'écrit plus la boucle, seulement ce qu'on fait sur un lot, dans des méthodes aux noms imposés (`training_step`, `validation_step`, `configure_optimizers`) que le `Trainer` appelle. Les données vont dans un `LightningDataModule`, réutilisable tel quel (tests, #5, #6).
- Le `Trainer` gère l'appareil, `train`/`eval`, `no_grad`, `zero_grad`/`backward`/`step` ; `self.log` remplace les `print` et les moyennes ; `torchmetrics` remplace la matrice de confusion faite à la main ; `ModelCheckpoint` et `EarlyStopping` remplacent le `if ... > best`.
- Le revers : la boucle devient invisible, et certaines erreurs ne plantent pas (sans `return loss`, le modèle n'apprend rien, sans message).
- Précision mixte (`16-mixed`) : 31 s par époque au lieu de 45 s, 1,9 Go de mémoire GPU au lieu de 3,1 Go, même score. Ce n'est pas une quantification : les poids restent en 32 bits.
- Score sur val (meilleur modèle, arrêt après 7 époques) : accuracy équilibrée 81,4 % (`32-true`) et 82,3 % (`16-mixed`), contre 79,1 % au #3. L'écart vient surtout du nombre d'époques et du hasard de l'entraînement ; `motor` reste la classe la plus faible (69 à 73 %).

### J3 : Passage à l'échelle et MLflow

**Configurations YAML et export ONNX** (détail dans [scripts/onnx/EXERCICES.md](scripts/onnx/EXERCICES.md)) :
- `LightningCLI` sort les réglages du code : un entraînement se lance avec un YAML, sans toucher au code. Une expérience = un petit YAML empilé sur `base.yaml` ; le `config.yaml` écrit dans le dossier du run permet de le refaire à l'identique.
- Le fichier ONNX contient le graphe et les poids, sans Python : c'est ce que DeepStream chargera au J4. La normalisation ImageNet est dedans, car DeepStream n'a qu'un facteur d'échelle pour les 3 canaux.
- L'export trace un exemple : modèle en `eval()`, taille de lot libre grâce à `dynamic_axes`.
- Vérification sur 256 images de val tirées au hasard : écart maximal de 1,3e-5 entre les logits PyTorch et ONNX, 100 % de classes identiques, même accuracy (89,8 %).
- DDP sur 2 GPU : 16 s par époque au lieu de 29 s. `batch_size` est par GPU (256 images par pas), et les métriques `torchmetrics` restent exactes ; `val_loss` demande `sync_dist=True`.

**Suivi d'expériences MLflow** (détail dans [scripts/mlflow/EXERCICES.md](scripts/mlflow/EXERCICES.md)) :
- Passer au suivi MLflow = changer le logger dans un YAML : `self.log` et `save_hyperparameters` deviennent métriques et paramètres du run, sans toucher au modèle. Ce que le logger n'envoie pas (la config, le modèle) s'ajoute à la main, sur le seul processus de rang 0 en DDP.
- Chaque run doit se suffire à lui-même : le modèle est exporté en ONNX juste après `fit` et rangé dans son run, car tous les runs écrasent le même `best.ckpt`. Le Model Registry ajoute un catalogue de versions, avec un alias (`champion`) qui désigne le modèle en service.
- L'interface affiche la **dernière** époque, pas le modèle exporté : comparer deux runs dessus a d'abord donné +31 pts sur `motor` au lieu de +19. Les vraies valeurs se relisent dans l'historique des métriques, à l'époque du meilleur `val_balanced_acc`.
- Perte pondérée (`N / (K x n_classe)`, poids de 0,54 pour `car` à 6,3 pour `motor`) : `val_balanced_acc` 0,806 -> 0,830 ; `motor` 66 % -> 85 %, `bus` 76 % -> 79 % ; prix : `car` 91 % -> 87,5 %, `val_acc` 89,4 % -> 86,3 %. `val_loss` n'est plus comparable entre les deux runs. Modèle retenu pour DeepStream : le pondéré, plus équilibré entre les classes.
- Un seul run par réglage ne prouve pas grand-chose : il faudrait plusieurs graines et un écart nettement plus grand que leur dispersion. `lr` doublé sur le run pondéré : 0,80 contre 0,83, courbe de `val_loss` plus irrégulière (une seule graine).

### J4 : DeepStream

**Détecteur, suivi et classifieur** (détail dans [scripts/deepstream/EXERCICES.md](scripts/deepstream/EXERCICES.md)) :
- GStreamer enchaîne des éléments qui négocient leur format (les caps) ; DeepStream garde l'image sur le GPU (`memory:NVMM`) du décodage à l'encodage. Les résultats (boîtes, classes, identifiants) ne sont pas dans l'image mais dans des métadonnées, que `nvdsosd` dessine à la fin.
- `deepstream-app` construit le pipeline à partir d'un fichier à sections : le détecteur NVIDIA (TrafficCamNet) donne boîte + classe grossière, le suivi (NvDCF, NvSORT) un identifiant, et mon classifieur (le `champion` MLflow + une softmax ajoutée au graphe ONNX) précise `car`, `truck`, `bus`, `motor`, `bike`.
- Le point clé : traduire `build_transforms(train=False)` en paramètres `nvinfer` (`net-scale-factor` = 1/255, RGB, image étirée, pas d'`offsets` car la normalisation est dans l'ONNX). Une erreur ne plante pas : elle donne de mauvaises classes. Le seuil (`classifier-threshold`) ne protège pas des objets jamais vus : la softmax fait toujours une somme de 1.
- Moteur TensorRT : 31 s de construction au 1er lancement, 2,9 s ensuite avec `model-engine-file`. On livre l'ONNX, pas le moteur, qui ne vaut que pour un GPU, une version de TensorRT, une taille de lot et une précision.
- Vitesse (1 GPU, sortie `fakesink`) : ~ 1 590 i/s pour le détecteur seul comme avec le suivi et le classifieur, plus de 50 fois le temps réel. Erreurs vues : `bus` / `truck` confondus, pickups classés `truck` (la convention d'annotation de BDD100K).

### J5 : Assemblage

**Démo finale** (détail dans [scripts/demo/EXERCICES.md](scripts/demo/EXERCICES.md)) :
- Une commande, `bash scripts/demo/demo.sh <extrait>`, enchaîne 4 étapes dans deux conteneurs (`docker compose exec -T`) : Python dans `train`, `deepstream-app` dans `deepstream`. `set -euo pipefail` arrête tout à la 1re erreur.
- La config de la démo est **générée** (`set_option`, testé) à partir de `app.txt`, dans `/work/demo/<extrait>/` : plus de modification à la main, et une clé mal écrite lève `KeyError` au lieu d'être ignorée en silence.
- FFmpeg assemble deux vidéos avec `-filter_complex` (`hstack`, `scale=1920:-2`, `drawtext`) ; en Python, le filtre entier est **un seul** élément de la liste.
- Pièges vus : `docker compose up` recrée le conteneur du Dev Container (d'où `--no-recreate`) ; le chemin à donner est celui vu des conteneurs ; si l'alias `champion` change, le moteur TensorRT en cache est toujours celui de l'ancien modèle, sans aucun message.
