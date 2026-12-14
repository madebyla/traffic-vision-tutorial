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

Dans le Dev Container, `echo $TORCH_HOME` doit afficher `/work/torch`.

Vérifie si le serveur a accès au site des poids :

```bash
curl -sI --max-time 10 https://download.pytorch.org/models/resnet18-f37072fd.pth | head -1; echo "code retour : $?"
```

S'il est bloqué (pas de `HTTP/... 200`) :
1. Sur le PC, télécharge `https://download.pytorch.org/models/resnet18-f37072fd.pth` (45 Mo) avec le navigateur.
2. Glisse-le depuis l'explorateur Windows vers `/work/torch/hub/checkpoints/` dans l'explorateur de VS Code (`/work` ajouté à l'espace de travail).
3. Vérifie qu'il est intact : `sha256sum /work/torch/hub/checkpoints/resnet18-f37072fd.pth` doit commencer par `f37072fd`.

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

  53 901 images en train et 23 856 en val : exactement les totaux du tableau du #2.

- Dans quel ordre sont les dimensions d'un tenseur image ? Pourquoi les valeurs ne sont-elles pas entre 0 et 1 ?

  (canaux, hauteur, largeur), soit `(3, 224, 224)`. Attention, PIL donne l'ordre inverse : `img.size = (largeur, hauteur)`.

  `ToTensor` met les valeurs entre 0 et 1, puis `Normalize` les centre autour de 0 avec la moyenne et l'écart-type d'ImageNet : elles vont à peu près de -2 à +2,6.

- Pourquoi normaliser avec la moyenne et l'écart-type d'**ImageNet**, et pas ceux de nos découpes ?

  Le modèle a été pré-entraîné sur des images normalisées ainsi : il faut lui garder la même règle de conversion pixel -> nombre. C'est aussi la convention pour tous les modèles `torchvision`.

- `Resize((224, 224))` déforme l'image. Pourquoi accepter cette déformation ?

  Au J4, DeepStream étirera de toute façon chaque boîte à 224 x 224, sans garder les proportions. Ce qui compte, c'est que le prétraitement soit identique entre l'entraînement et l'inférence.

- Pourquoi des augmentations et `shuffle=True` en train seulement ?

  - `shuffle` : les images sont rangées par classe. Sans mélange, le modèle verrait d'abord toutes les `car`, puis tous les `truck`..., et serait surtout bon sur les dernières classes vues. En val, on évalue seulement, sans apprendre : l'ordre ne change pas le score.
  - Augmentations : en train, elles aident le modèle à généraliser. En val, on veut des images au plus près du terrain, et identiques d'une évaluation à l'autre pour que les scores restent comparables.

- Pourquoi la liste `CLASSES` est-elle écrite en dur, au lieu d'être lue dans les noms des dossiers ?

  - Un split pourrait ne pas avoir de dossier pour une classe, ce qui décalerait les numéros des suivantes. On pourrait aussi vouloir regrouper ou renommer des classes.
  - Surtout, le modèle ne sort que des numéros : ils doivent rester les mêmes entre l'entraînement et l'inférence. À l'inférence (ONNX, DeepStream), il n'y a pas de dossiers à lire.
---

## 2. Le test `pytest`

Complète `test_dataloader_batch` dans [tests/test_data.py](../../tests/test_data.py), puis :

```bash
pytest -v
```

Le test crée lui-même un faux dossier de découpes (la *fixture* `fake_crops`) : il ne dépend pas de `/work` et tourne en une seconde.

**Question :** pourquoi tester sur de fausses images plutôt que sur les vraies ?

- Pas besoin d'avoir de dataset à disposition, ce qui est peut etre pratique dans une CI.
- On connaît la réponse attendue. La fixture crée exactement 3 images par classe, donc len == 15 se vérifie à coup sûr. Avec les vraies données, le nombre attendu change si on refait les découpes (autre MIN_SIZE, autre plafond), et le test casserait alors que le code est juste.
- On choisit les cas à tester. La fixture crée exprès des images de tailles différentes, pour vérifier que Resize les ramène toutes à 224 x 224. Sur les vraies données, on ne contrôle pas ce qu'on teste.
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

Un score par classe, dans l'ordre de `CLASSES` : des **logits**. La dernière couche est un `nn.Linear`, qui ne fait que des multiplications et des additions : les scores peuvent être négatifs ou supérieurs à 1, et leur somme ne vaut pas 1. Plus le score est haut, plus le modèle penche pour cette classe.

  Pour obtenir des probabilités, on applique `torch.softmax(logits, dim=1)`. On ne la met pas dans le modèle :
  `CrossEntropyLoss` attend des logits et fait la softmax elle-même, de façon plus stable numériquement ;
  pour prédire la classe, `argmax` donne le même résultat sur les logits et sur les probabilités.

- Pourquoi partir de poids pré-entraînés plutôt que de poids aléatoires ?

 Le réseau a déjà appris sur 1,2 million de photos d'ImageNet à reconnaître des formes générales (contours, textures, roues, vitres) ; il ne reste qu'à lui apprendre à les combiner pour nos 5 classes. Avec nos 54 000 découpes, on n'aurait pas assez d'images pour tout apprendre depuis zéro, et l'entraînement serait bien plus long.
 
 ---

## 4. La boucle d'entraînement

Complète `train_one_epoch`, le début de la boucle d'`evaluate` (les métriques sont fournies) et la boucle de `main` dans [train.py](train.py).

Commence par un essai rapide : `LIMIT_BATCHES = 20`, `EPOCHS = 2`. La perte doit baisser. Puis remets `LIMIT_BATCHES = None`, `EPOCHS = 5`, et lance l'entraînement complet en arrière-plan :

```bash
nohup python scripts/pytorch/train.py > /work/models/train_pytorch.log 2>&1 &
tail -f /work/models/train_pytorch.log
```

Pendant ce temps, dans un autre terminal : `nvidia-smi` (utilisation du GPU).

**Questions :**

- À quoi servent `model.train()` / `model.eval()` ? Et `torch.no_grad()` ?

  `model.train()` et `model.eval()` ne lancent rien : ils changent le mode de certaines couches. Le modèle a les mêmes couches dans les deux modes.

  | Couche | `model.train()` | `model.eval()` |
  |---|---|---|
  | `BatchNorm` | normalise avec les statistiques du lot en cours et met à jour sa moyenne glissante | utilise la moyenne glissante mémorisée, figée |
  | `Dropout` | éteint des neurones au hasard | désactivé |

  En eval, la prédiction d'une image ne dépend plus du lot ni du hasard : c'est indispensable en inférence, où un lot peut ne contenir qu'une image. Oublier `model.eval()` fausse le score de val sans aucune erreur.

  `torch.no_grad()` : PyTorch ne calcule ni ne garde le graphe des gradients, inutile sans l'optimizer en mode validation

- Que se passe-t-il si on oublie `optimizer.zero_grad()` ?

  Les gradients s'additionnent d'un lot à l'autre : chaque `step()` utilise la somme de tous les gradients passés. Les pas deviennent de plus en plus grands et ne correspondent plus au lot actuel : l'apprentissage devient instable et la perte peut exploser.

- Pourquoi garder le meilleur modèle selon l'**accuracy équilibrée** plutôt que l'accuracy ?

  L'accuracy est dominée par la classe la plus représentée. Un modèle qui répond toujours " car " aurait 84 % d'accuracy sur val (20 000 / 23 856), mais une accuracy équilibrée de 20 % (100 % sur `car`, 0 % sur les 4 autres classes). L'accuracy équilibrée, moyenne des rappels par classe, donne le même poids à chaque classe, y compris aux classes rares comme `motor`.

---

## 5. Le score de référence

Complète la fin de `main` (rechargement de `best.pt`, rappel par classe et matrice de confusion), puis remplis le tableau.

| | Valeur |
|---|---:|
| Époques, durée d'une époque | 5, 45s |
| Perte train / val (dernière époque) | 0.307 / 0.321|
| Accuracy val |89.2% |
| Accuracy équilibrée val | 79.1% |
| Rappel `car` / `truck` / `bus` / `motor` / `bike` | 90% 88.6% 66.6% 61.5% 88.1%|

| vrai v / prédit -> | `car` | `truck` | `bus` | `motor` | `bike` | Total | Rappel |
|---|---:|---:|---:|---:|---:|---:|---:|
| `car` | **18 109** | 1 415 | 223 | 133 | 120 | 20 000 | 90,5 % |
| `truck` | 132 | **2 007** | 110 | 3 | 12 | 2 264 | 88,6 % |
| `bus` | 43 | 262 | **616** | 0 | 4 | 925 | 66,6 % |
| `motor` | 25 | 4 | 0 | **115** | 43 | 187 | 61,5 % |
| `bike` | 23 | 7 | 0 | 27 | **423** | 480 | 88,1 % |

**Questions :**
- Quelle classe est la moins bien reconnue ? Avec quelle autre est-elle confondue ?

  `motor` (61,5 % de rappel) : 43 de ses 187 images sont prises pour des `bike`. Ce sont deux deux-roues de silhouette proche, souvent petits ou de nuit, et `motor` est la classe la plus rare en train (1 707 images). Vient ensuite `bus` (66,6 %), dont 262 images sur 925 sont prises pour des `truck`.
- Pourquoi ne pas évaluer sur test maintenant ?

On ne règle jamais l'entraînement en regardant le test. Sinon on choisit, parmi plusieurs essais, celui qui tombe le mieux sur ces images-là, et la note de test devient trop optimiste. Le test sert une seule fois, à la fin, sur le modèle `champion`.