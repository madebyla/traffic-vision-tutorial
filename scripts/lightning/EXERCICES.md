# #4 : Lightning

Objectif : refaire l'entraînement du #3 avec PyTorch Lightning. Le modèle, les données et le score restent les mêmes, mais tu n'écris plus la boucle. À la fin, tu dois pouvoir dire, pour chaque ligne de ta boucle du #3, quelle partie de Lightning la remplace.

Tout se fait dans le Dev Container. Les fichiers :

| Fichier | Rôle |
|---|---|
| [src/trafic/lit.py](../../src/trafic/lit.py) | `VehicleDataModule` (les données) et `LitClassifier` (le modèle et son entraînement), réutilisés en #5 et #6 |
| [tests/conftest.py](../../tests/conftest.py) | la fixture `fake_crops`, déplacée ici pour servir à tous les tests (elle crée maintenant train **et** val) |
| [tests/test_lit.py](../../tests/test_lit.py) | un entraînement éclair sur CPU |
| [train.py](train.py) | le `Trainer`, les callbacks, le lancement |

`data.py` et `model.py` ne changent pas.

Qui fait quoi :

```
VehicleDataModule --lots--> Trainer --appelle--> LitClassifier.training_step / validation_step
  (quelles données)         (la boucle, l'appareil,     (ce qu'on calcule sur un lot)
                             les callbacks, les logs)
```

Référence du #3 sur val (5 époques, environ 45 s par époque) : accuracy 89,2 %, accuracy équilibrée 79,1 %.

---

## 1. `LightningDataModule`

Complète `VehicleDataModule` dans [lit.py](../../src/trafic/lit.py). C'est `make_loaders` du #3, rangé dans une classe.

Vérifie dans `python` :

```python
from trafic.lit import VehicleDataModule
dm = VehicleDataModule()
dm.setup("fit")
len(dm.train_set), len(dm.val_set)
images, labels = next(iter(dm.val_dataloader()))
images.shape, labels.shape
```

**Questions :**
- Pourquoi créer les datasets dans `setup` plutôt que dans `__init__` ? (Indice : en #5, un processus par GPU.)

  `setup` est appelée par le `Trainer` dans chaque processus (un par GPU en #5). Chaque processus construit
  donc ses propres datasets, au lieu de recevoir une copie. Convention Lightning : `__init__` range les
  paramètres, `setup` crée les données. (Le partage des lots entre GPU, lui, est fait par Lightning.)

- Qu'apporte une classe par rapport à la fonction `make_loaders` du #3 ? Pense à qui d'autre aura besoin des mêmes données (#5, #6).

Elle regroupe tout ce qui concerne les données (fichiers, transformations, lots,
  paramètres) en un objet qu'on passe au `Trainer` et qu'on réutilise tel quel.

---

## 2. `LightningModule`

Complète `LitClassifier` dans [lit.py](../../src/trafic/lit.py) : `__init__`, `training_step`, `validation_step`, `configure_optimizers`. `forward` et `on_validation_epoch_end` sont fournis.

Vérifie dans `python` :

```python
import torch
from trafic.lit import LitClassifier
model = LitClassifier()
model(torch.randn(2, 3, 224, 224)).shape
model.hparams
model.configure_optimizers()
```

**Questions :**
- Dans ton `training_step`, où sont passés `.to(device)`, `zero_grad`, `backward` et `step` ?

Ils sont gérés par Lightning. Le `Trainer` envoie le lot sur le GPU
  avant d'appeler `training_step`, puis fait `zero_grad`, `backward` et `step` avec la perte qu'elle renvoie (d'où le `return loss` indispensable).

- Et `model.train()`, `model.eval()`, `torch.no_grad()` ?

C'est le slip qui gère ça dans le trainer. `train()` avant les lots
  de train, `eval()` et `no_grad()` avant ceux de val.

- `self.log("val_acc", self.val_acc)` passe l'objet métrique, pas un nombre. Qu'est-ce que ça change par rapport à `self.log("val_acc", self.val_acc(preds, labels))` ? (Indice : la valeur d'un lot, ou celle de toute l'époque.)

`self.val_acc(preds, labels)` renvoie la valeur du lot ;
  Lightning ferait la moyenne des lots. En passant l'objet, les compteurs s'accumulent sur toute l'époque et la valeur est calculée une fois à la fin. Indispensable pour l'accuracy équilibrée : la val est rangée par classe, un lot n'en contient souvent qu'une, et une moyenne des rappels par lot serait fausse.

---

## 3. `Trainer`, callbacks et test

Complète le `Trainer` dans [train.py](train.py), puis `test_fast_dev_run` dans [tests/test_lit.py](../../tests/test_lit.py) :

```bash
pytest -v
```

Les trois tests doivent passer : les deux du #3, maintenant avec la fixture de `conftest.py`, et le nouveau.

Puis un essai rapide sur les vraies données : `LIMIT_BATCHES = 20`, `MAX_EPOCHS = 2`.

```bash
python scripts/lightning/train.py
```

Avant la première époque, Lightning fait une *sanity check* : 2 lots de val, juste pour vérifier que la validation ne plante pas. Regarde ensuite ce que contient `/work/models/lightning/` (le checkpoint et `lightning_logs/version_0/metrics.csv`).

**Questions :**
- **À quoi sert la *sanity check* ?** 

Avant la première époque, Lightning passe 2 lots de val pour vérifier
  que `validation_step` ne plante pas. Sans elle, une erreur dans la val n'apparaîtrait qu'après toute
  une époque d'entraînement (45 s ici, des heures sur un gros jeu de données).
  Son accuracy équilibrée n'a aucun sens : la val est rangée par classe, donc les 2 premiers lots ne
  contiennent que des `car`. Les 4 autres classes ont un rappel de 0, et la moyenne est écrasée.

- **Pourquoi pas la même grandeur pour les deux callbacks ?** 

Ils ne répondent pas à la même question.

  `ModelCheckpoint` choisit **quel modèle garder** : on veut le meilleur sur ce qui compte pour nous,
  reconnaître toutes les classes, donc l'accuracy équilibrée. 
  
  `EarlyStopping` décide **quand arrêter** :
  la perte de val est un signal plus fin et plus régulier (elle bouge même quand les prédictions ne
  changent pas de classe), et elle remonte dès que le modèle commence à sur-apprendre.
  Avec `patience=0`, l'entraînement s'arrêterait à la première époque sans amélioration, alors que la
  perte de val fluctue naturellement d'une époque à l'autre : on couperait trop tôt un modèle qui
  aurait encore progressé.

- **Que vérifie `fast_dev_run` ?** 

Que tout s'enchaîne sans planter : données -> lot -> modèle -> perte ->
  `backward` -> optimiseur -> val -> métriques, avec les bons noms passés à `self.log`. En quelques secondes,
  sur CPU, sans les vraies données.

  **Ce qu'il ne vérifie pas :** que le modèle apprend (1 seul lot, poids aléatoires), que les scores sont
  bons, la vitesse, le GPU, les callbacks et le logger (désactivés), ni les vraies données (fausses images).

---

## 4. Précision mixte et entraînement complet

Remets `LIMIT_BATCHES = None`, puis lance deux entraînements complets, l'un après l'autre, en arrière-plan :

1. `PRECISION = "32-true"` (comme au #3)
2. `PRECISION = "16-mixed"`

```bash
nohup python scripts/lightning/train.py > /work/models/train_lightning_32.log 2>&1 &
tail -f /work/models/train_lightning_32.log
```

Change le nom du log pour le second (`train_lightning_16.log`), sinon il écrase le premier. Le second écrase aussi `best.ckpt` : garde celui que tu préfères en le renommant entre les deux.

`tail -f` ne s'arrête jamais seul : `Ctrl+C` le quitte sans arrêter l'entraînement. Pendant ce temps, `nvidia-smi` montre la mémoire et l'utilisation du GPU.

**Questions :**
- Qu'est-ce qui est calculé en 16 bits, et qu'est-ce qui reste en 32 bits ?

Les poids restent en 32 bits mais les calculs de gradients passent en 16bits.

- Quel gain de temps par époque ? De mémoire GPU ? Le score change-t-il ?

On passe de 45s à 31s
On passe de 3.1 Go à 1.9 Go
Le score val_balanced_acc=0.80 (32bits) contre val_balanced_acc=0.82 (16bits)

- Si le gain de temps est faible, qu'est-ce qui pourrait limiter la vitesse, à part le GPU ? (Regarde l'utilisation du GPU dans `nvidia-smi`.)

 Le chargement des données sur le CPU : les workers doivent décoder chaque JPEG, le redimensionner et l'augmenter. Si le GPU va plus vite, il attend (utilisation sous 100 % dans `nvidia-smi`). La précision mixte n'accélère que le GPU.

- `EarlyStopping` s'est-il déclenché ? À quelle époque ?

En 32 : à l'époque 7/10
En 16 : à l'époque 7/10

---

## 5. Le bilan

Complète la fin de `main` dans [train.py](train.py) (réévaluation du meilleur modèle et affichage).

Pour la mettre au point sans réentraîner : `MAX_EPOCHS = 0` le temps des essais, et `ckpt_path=OUT_DIR / "best.ckpt"` au lieu de `"best"`. Sans entraînement, le `Trainer` ne connaît pas de " meilleur " modèle : il faut lui donner le fichier de l'entraînement précédent. Remets ensuite `MAX_EPOCHS = 10`.

| | #3 PyTorch | #4 `32-true` | #4 `16-mixed` |
|---|---:|---:|---:|
| Époques effectuées | 5 | 7 (arrêt anticipé) | 7 (arrêt anticipé) |
| Durée d'une époque | 45 s | 45 s | 31 s |
| Mémoire GPU (pic) | | 3,1 Go | 1,9 Go |
| Accuracy val | 89,2 % | 85,3 % | 90,7 % |
| Accuracy équilibrée val | 79,1 % | 81,4 % | 82,3 % |
| Rappel `car` / `truck` / `bus` / `motor` / `bike` | 90,5 / 88,6 / 66,6 / 61,5 / 88,1 | 85,5 / 88,6 / 73,1 / 72,7 / 87,1 | 92,5 / 82,6 / 78,5 / 69,0 / 89,2 |

Puis remplis la correspondance avec ta boucle du #3 :

| #3 : ce que tu écrivais | #4 : qui s'en charge |
|---|---|
| `make_loaders()` | `VehicleDataModule` : `setup` (datasets), `train_dataloader` / `val_dataloader` |
| `device = ...`, `.to(device)` | le `Trainer` (`accelerator="gpu", devices=1`) |
| `build_model`, `CrossEntropyLoss`, `AdamW` | `LitClassifier.__init__` (modèle, perte) et `configure_optimizers` (optimiseur) |
| `for epoch in range(EPOCHS)` | `trainer.fit` (`max_epochs`) |
| `model.train()` / `model.eval()`, `torch.no_grad()` | le `Trainer`, avant les lots de train et de val |
| `zero_grad()`, `backward()`, `step()` | le `Trainer`, avec la perte renvoyée par `training_step` |
| `total_loss += ...`, `n += ...` | `self.log(..., on_epoch=True)` : moyenne sur l'époque |
| matrice de confusion, rappels, accuracy équilibrée | `torchmetrics` (`MulticlassAccuracy`, `MulticlassRecall`) |
| `print(f"Époque ...")` | `self.log(..., prog_bar=True)` (barre de progression) et `CSVLogger` (`metrics.csv`) |
| `if ... > best: torch.save(...)` | `ModelCheckpoint(monitor="val_balanced_acc", mode="max")` |
| `torch.load("best.pt")` puis `evaluate` | `trainer.validate(..., ckpt_path=...)` |

**Questions :**

- **Les scores du #3 et du #4 diffèrent : grave ?** 

Non. Les écarts viennent du hasard de l'entraînement
  (poids initiaux de la dernière couche, ordre des lots, augmentations), du nombre d'époques (7 au lieu
  de 5) et de l'époque gardée par le checkpoint. Les petites classes amplifient tout : `motor` n'a que
  187 images en val. La précision mixte n'y est pour presque rien (le `32-true` diffère aussi du #3).
  Pour conclure qu'une méthode est meilleure, il faudrait plusieurs entraînements par méthode.


- **Ce que Lightning fait gagner :** moins de code et moins d'erreurs possibles (`.to(device)`,
  `no_grad`, `zero_grad`, `train`/`eval` ne s'oublient plus), et beaucoup de choses en une ligne :
  checkpoint, arrêt anticipé, précision mixte, logs, et bientôt le multi-GPU (#5).


- **Ce qui devient moins visible :** la boucle elle-même. Il faut savoir quand le `Trainer` appelle
  chaque méthode pour comprendre un problème, et certaines erreurs ne plantent pas : sans
  `return loss`, le modèle n'apprend rien, sans aucun message.