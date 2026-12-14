# Traffic Vision Tutorial

Tutoriel pratique pour apprendre **FFmpeg**, **PyTorch Lightning**, **MLflow**, **ONNX** et **DeepStream** en construisant un pipeline vidéo complet, de bout en bout, sous Docker.

*Hands-on tutorial (in French): dashcam videos -> NVIDIA detector -> vehicle-type classifier trained from scratch, with FFmpeg, PyTorch Lightning, MLflow, ONNX and DeepStream.*

![Démo : à gauche la vidéo brute, à droite le détecteur, le suivi et le classifieur entraîné pendant le tutoriel](demo.gif)

## Le fil rouge

```
videos dashcam  -->  detecteur NVIDIA  -->  suivi  -->  classifieur de type  -->  video annotee
  (BDD100K)          (DeepStream)                       car, truck, bus,
                                                        motor, bike
```

Le **détecteur** n'est pas entraîné ici : c'est TrafficCamNet, un modèle pré-entraîné fourni par NVIDIA avec DeepStream. Sur chaque image, il trouve les objets et donne leur boîte et une classe grossière (`car`, `person`, `bicycle`, `road_sign`). Il ne distingue pas une voiture d'un camion ou d'un bus : c'est le rôle du classifieur, qui regarde chaque boîte `car` et précise le type de véhicule. Entre les deux, le suivi donne à chaque véhicule un identifiant qui reste le même d'une image à l'autre.

Le classifieur est **entraîné pendant le tutoriel**, sur les véhicules découpés dans les images de [BDD100K](https://www.vis.xyz/bdd100k/), puis branché dans DeepStream.

## Les branches

| Branche | Contenu | Pour qui |
|---|---|---|
| [`subject`](../../tree/subject) | Énoncés (`EXERCICES.md`) et squelettes de code avec des `TODO` | Pour faire le tutoriel |
| [`solution`](../../tree/solution) | Le projet résolu, avec les astuces notées en chemin (`ASTUCES.md`) et ce qu'apporte chaque chapitre (`README.md`) | Pour vérifier ou se débloquer |
| `main` | Cette page | Pour découvrir le projet |

Les deux branches ont **un commit par chapitre**, et partent du même chapitre 0.

## Comment suivre le tutoriel

```bash
git clone -b subject https://github.com/madebyla/traffic-vision-tutorial.git
cd traffic-vision-tutorial
```

1. Suivre la mise en route du `README.md` de `subject` (serveur, `.env`, Dev Container).
2. Pour chaque chapitre, lire `scripts/<chapitre>/EXERCICES.md` : le principe, un exemple jouet, puis l'exercice et ses questions.
3. Compléter les `TODO` du code. Quand un test est fourni, `pytest` dit si c'est juste.
4. Bloqué ? Comparer avec la solution, un fichier à la fois :

```bash
git fetch origin solution
git diff subject origin/solution -- src/trafic/data.py
```

## Les chapitres

| # | Chapitre | Thème | Énoncé |
|---|---|---|---|
| 0 | Infrastructure | Docker Compose, Dev Container VS Code (fourni, sans exercice) | - |
| 1 | FFmpeg | Inspecter, découper, réencoder une vidéo ; NVENC contre `libx264` | [ffmpeg](../../blob/subject/scripts/ffmpeg/EXERCICES.md) |
| 2 | Données BDD100K | Lire les annotations, découper les véhicules, équilibrer les classes | [data](../../blob/subject/scripts/data/EXERCICES.md) |
| 3 | PyTorch pur | Dataset, modèle, boucle d'entraînement écrite à la main | [pytorch](../../blob/subject/scripts/pytorch/EXERCICES.md) |
| 4 | Lightning | Réécrire l'entraînement avec PyTorch Lightning | [lightning](../../blob/subject/scripts/lightning/EXERCICES.md) |
| 5 | Configurations YAML et ONNX | LightningCLI, 2 GPU (DDP), export du modèle en ONNX | [onnx](../../blob/subject/scripts/onnx/EXERCICES.md) |
| 6 | MLflow | Suivi et comparaison des expériences, registre de modèles | [mlflow](../../blob/subject/scripts/mlflow/EXERCICES.md) |
| 7 | DeepStream | Détecteur, suivi et classifieur sur les vidéos, moteur TensorRT | [deepstream](../../blob/subject/scripts/deepstream/EXERCICES.md) |
| 8 | Démo finale | Du modèle MLflow à la vidéo de démonstration, en une commande | [demo](../../blob/subject/scripts/demo/EXERCICES.md) |

## Fait avec Claude Code

Tout le code de ce dépôt a été écrit avec [Claude Code](https://claude.com/claude-code), utilisé comme professeur : il prépare les énoncés et les squelettes de chaque chapitre ; l'élève fait les exercices sur le serveur ; Claude Code corrige le code, donne des indices et répond aux questions.

Ses consignes sont dans le skill [`.claude/skills/professeur/SKILL.md`](.claude/skills/professeur/SKILL.md) : comment préparer un chapitre, accompagner les exercices (des indices plutôt que la solution), puis clore le chapitre. Pour suivre le tutoriel de la même façon, copier ce dossier dans `~/.claude/skills/professeur/` : le skill est alors disponible dans tous les projets, quelle que soit la branche (`/professeur`).

## Prérequis

- Une machine Linux avec un **GPU NVIDIA** (2 pour l'entraînement multi-GPU du chapitre 5, facultatif), Docker et le NVIDIA Container Toolkit.
- VS Code avec les extensions **Remote - SSH** et **Dev Containers** (si la machine est distante).
- Le dataset **BDD100K**, à télécharger soi-même depuis son site officiel (il n'est pas fourni ici, voir sa licence).
- Pour le chapitre 7 : l'image `nvcr.io/nvidia/deepstream` (NVIDIA NGC).
