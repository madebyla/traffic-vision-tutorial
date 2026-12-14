# #3 : PyTorch pur

Objectif : entraîner le classifieur de véhicules avec une boucle écrite à la main, pour comprendre ce que Lightning fera à ta place en #4. Le score obtenu sur val servira de référence.

Tout se fait dans le Dev Container. Les fichiers :

| Fichier | Rôle |
|---|---|
| [src/trafic/data.py](../../src/trafic/data.py) | transformations (fournies) et `Dataset` (réutilisés en #4) |
| [src/trafic/model.py](../../src/trafic/model.py) | le modèle (réutilisé en #4) |
| [tests/test_data.py](../../tests/test_data.py) | tests `pytest` du `Dataset` |
| [train.py](train.py) | la boucle d'entraînement |

Le chemin d'une image jusqu'au modèle :

```
fichier .jpg --Dataset--> (tenseur 3x224x224, label) --DataLoader--> lot (128x3x224x224, 128) --> modèle --> 128x5 scores
```

---

## 0. Préparation : les poids pré-entraînés (une seule fois)

Quand on lui demande un modèle pré-entraîné, `torchvision` cherche le fichier des poids dans `$TORCH_HOME/hub/checkpoints/`, et le télécharge seulement s'il n'y est pas. Le serveur ne peut pas le télécharger : on le dépose à la main.

`docker-compose.yml` fixe `TORCH_HOME=/work/torch` (donc `~/trafic_work/torch` sur le serveur), pour que le fichier survive quand le conteneur est recréé. Pour en tenir compte, depuis un terminal SSH sur le serveur :

```bash
mkdir -p ~/trafic_work/torch/hub/checkpoints
docker compose up -d
```

Dans le Dev Container, `echo $TORCH_HOME` doit afficher `/work/torch`. Si la ligne est vide, le conteneur n'a pas été recréé : *Reopen in Container* se rattache à un conteneur déjà en marche sans le recréer.

`/work` est un dossier à part, à la racine du conteneur, pas un sous-dossier du dépôt : dans le conteneur, garde le `/` du début (`mkdir -p /work/torch/hub/checkpoints`).

Vérifie si le serveur a accès au site des poids :

```bash
curl -sI --max-time 10 https://download.pytorch.org/models/resnet18-f37072fd.pth | head -1; echo "code retour : $?"
```

S'il est bloqué (pas de `HTTP/... 200`) :
1. Sur le PC, télécharge `https://download.pytorch.org/models/resnet18-f37072fd.pth` (45 Mo) avec le navigateur.
2. Glisse-le depuis l'explorateur Windows vers `/work/torch/hub/checkpoints/` dans l'explorateur de VS Code (`/work` ajouté à l'espace de travail).
3. Vérifie qu'il est intact : `sha256sum /work/torch/hub/checkpoints/resnet18-f37072fd.pth` doit commencer par `f37072fd`. Garde le nom exact : un navigateur peut ajouter ` (1)`.

---

## 1. `Dataset` et `DataLoader`

Un `Dataset` répond à deux questions : combien d'éléments (`__len__`) et quel est l'élément `i` (`__getitem__`). Le `DataLoader` regroupe les éléments en lots, les mélange, et les prépare en parallèle dans plusieurs processus (`num_workers`).

a) Lis `build_transforms` dans [data.py](../../src/trafic/data.py) (fournie), puis complète `VehicleDataset` (même fichier) et `make_loaders` dans [train.py](train.py).

b) Vérifie dans `python` :

```python
from trafic.data import VehicleDataset, build_transforms
ds = VehicleDataset("val", build_transforms(train=False))
len(ds)
x, y = ds[0]
x.shape, x.dtype, x.min(), x.max(), y
```

**Questions :**
- Combien d'images dans train et val ? Retrouves-tu le tableau du #2 ?
- Dans quel ordre sont les dimensions d'un tenseur image ? Pourquoi les valeurs ne sont-elles pas entre 0 et 1 ?
- Pourquoi normaliser avec la moyenne et l'écart-type d'**ImageNet**, et pas ceux de nos découpes ?
- `Resize((224, 224))` déforme l'image (un bus allongé devient carré). Pourquoi accepter cette déformation ? (Indice : au J4, c'est DeepStream qui redimensionnera les véhicules avant ton modèle.)
- Pourquoi des augmentations et `shuffle=True` en train seulement ?
- Pourquoi la liste `CLASSES` est-elle écrite en dur, au lieu d'être lue dans les noms des dossiers ?

---

## 2. Le test `pytest`

Complète `test_dataloader_batch` dans [tests/test_data.py](../../tests/test_data.py), puis :

```bash
pytest -v
```

Le test crée lui-même un faux dossier de découpes (la *fixture* `fake_crops`) : il ne dépend pas de `/work` et tourne en une seconde.

**Question :** pourquoi tester sur de fausses images plutôt que sur les vraies ?

---

## 3. Le modèle pré-entraîné

Complète `build_model` dans [model.py](../../src/trafic/model.py), puis :

```python
import torch
from trafic.model import build_model
model = build_model(5)
model.fc
model(torch.randn(2, 3, 224, 224)).shape
```

Si torchvision affiche `Downloading: ...`, le fichier des poids n'est pas au bon endroit ou pas au bon nom (exercice 0).

Dans `main` de [train.py](train.py), crée ensuite le modèle, la perte et l'optimiseur.

**Questions :**
- Que contiennent les 5 valeurs de sortie d'une image ? Pourquoi ne sont-elles pas des probabilités ?
- Pourquoi partir de poids pré-entraînés plutôt que de poids aléatoires ?

---

## 4. La boucle d'entraînement

Complète `train_one_epoch`, le début de la boucle d'`evaluate` (les métriques sont fournies) et la boucle de `main` dans [train.py](train.py).

Commence par un essai rapide : `LIMIT_BATCHES = 20`, `EPOCHS = 2`. La perte doit baisser. Puis remets `LIMIT_BATCHES = None`, `EPOCHS = 5`, et lance l'entraînement complet en arrière-plan :

```bash
nohup python scripts/pytorch/train.py > /work/models/train_pytorch.log 2>&1 &
tail -f /work/models/train_pytorch.log
```

Pendant ce temps, dans un autre terminal : `nvidia-smi` (utilisation du GPU). `tail -f` ne s'arrête jamais seul : `Ctrl+C` le quitte sans arrêter l'entraînement.

Pièges rencontrés :
- `Appareil : cpu` avec `Failed to initialize NVML: Unknown Error` dans `nvidia-smi` : le conteneur a perdu l'accès aux GPU. Ce n'est pas le code : si `nvidia-smi` marche sur le serveur, `docker compose up -d --force-recreate train` (terminal SSH), puis *Reload Window*. N'exporte pas `CUDA_VISIBLE_DEVICES` à la main.
- Avec `LIMIT_BATCHES`, l'accuracy équilibrée de val peut valoir `nan`. Regarde comment sont rangées les images de val, et lesquelles tombent dans les 20 premiers lots.
- Une erreur qui persiste alors que le code collé semble juste : vérifie que le fichier lancé est bien celui que tu modifies (`git status`, chemin de l'onglet).

**Questions :**
- À quoi servent `model.train()` / `model.eval()` ? Et `torch.no_grad()` ?
- Que se passe-t-il si on oublie `optimizer.zero_grad()` ?
- Pourquoi garder le meilleur modèle selon l'**accuracy équilibrée** plutôt que l'accuracy ? (Rappel : val contient 20 000 `car` pour 187 `motor`.)

---

## 5. Le score de référence

Complète la fin de `main` (rechargement de `best.pt`, rappel par classe et matrice de confusion), puis remplis le tableau.

Pour mettre au point cette partie sans réentraîner : `EPOCHS = 0` le temps des essais. La boucle ne fait aucun tour, `best.pt` n'est pas écrasé, et le script recharge celui de l'entraînement précédent. Remets ensuite `EPOCHS = 5`.

| | Valeur |
|---|---:|
| Époques, durée d'une époque | |
| Perte train / val (dernière époque) | |
| Accuracy val | |
| Accuracy équilibrée val | |
| Rappel `car` / `truck` / `bus` / `motor` / `bike` | |

**Questions :**
- Quelle classe est la moins bien reconnue ? Avec quelle autre est-elle confondue ?
- Pourquoi ne pas évaluer sur test maintenant ?
