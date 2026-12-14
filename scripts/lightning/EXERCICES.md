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

Référence : ton tableau de l'exercice 5 du #3 (durée d'une époque, accuracy et accuracy équilibrée sur val, rappel par classe).

Utilise le paquet `lightning` (`import lightning as L`). L'image contient aussi l'ancien `pytorch_lightning` : ne mélange pas les deux, un callback de l'un est refusé par le `Trainer` de l'autre. Un exemple trouvé en ligne qui écrit `pl.` se convertit en `L.`.

---

## 0. Lightning en 10 minutes (à lire avant de coder)

Au #3, tu écrivais **tout** : la boucle, et ce qu'on fait sur chaque lot. Avec Lightning, tu écris **seulement ce qu'on fait sur un lot**, dans des méthodes aux noms imposés. Le `Trainer` écrit la boucle et appelle tes méthodes au bon moment. En gros (pseudo-code) :

```python
datamodule.setup("fit")
optimizer = model.configure_optimizers()
for epoch in range(max_epochs):
    model.train()
    for batch_idx, batch in enumerate(datamodule.train_dataloader()):
        batch = batch.to(device)                                  # fait pour toi
        loss = model.training_step(batch, batch_idx)              # <- TOI
        optimizer.zero_grad(); loss.backward(); optimizer.step()  # fait pour toi
    model.eval()
    with torch.no_grad():
        for batch_idx, batch in enumerate(datamodule.val_dataloader()):
            model.validation_step(batch, batch_idx)               # <- TOI
    model.on_validation_epoch_end()
    # callbacks (ModelCheckpoint, EarlyStopping) : ils lisent les valeurs passées à self.log
```

| Méthode | Ce qu'elle doit faire | Équivalent au #3 |
|---|---|---|
| `setup(stage)` | créer les datasets | début de `make_loaders` |
| `train_dataloader()` / `val_dataloader()` | **renvoyer** un `DataLoader` | fin de `make_loaders` |
| `__init__` | créer modèle, perte, métriques | ligne `model, loss_fn, ... =` |
| `training_step(batch, batch_idx)` | **renvoyer la perte** d'un lot | étapes 2-3 de `train_one_epoch` |
| `validation_step(batch, batch_idx)` | perte et métriques d'un lot, sans rien renvoyer | intérieur de la boucle d'`evaluate` |
| `configure_optimizers()` | **renvoyer** l'optimiseur | ligne `optimizer = ...` |

`self.log("nom", valeur)` remplace les `print` et les `total_loss += ...` : Lightning fait la moyenne sur l'époque, l'affiche, l'écrit dans le CSV, et les callbacks retrouvent la valeur par son nom.

Les signatures sont un **contrat** : c'est le `Trainer` qui appelle `setup(stage)` ou `training_step(batch, batch_idx)` avec ces arguments. Garde-les tous, même ceux que tu n'utilises pas, sinon `TypeError`.

Un exemple complet sur un autre problème (prédire `y = 2x`), à coller dans `python` pour le voir tourner. C'est la même forme que ce que tu vas écrire :

```python
import lightning as L
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

class ToyData(L.LightningDataModule):
    def __init__(self, batch_size: int = 16):
        super().__init__()
        self.batch_size = batch_size

    def setup(self, stage):
        x = torch.randn(1000, 1)
        self.train_set = TensorDataset(x, 2 * x)
        self.val_set = TensorDataset(x[:200], 2 * x[:200])

    def train_dataloader(self):
        return DataLoader(self.train_set, batch_size=self.batch_size, shuffle=True)

    def val_dataloader(self):
        return DataLoader(self.val_set, batch_size=self.batch_size)

class ToyModel(L.LightningModule):
    def __init__(self, lr: float = 1e-2):
        super().__init__()
        self.save_hyperparameters()  # range lr dans self.hparams
        self.model = nn.Linear(1, 1)
        self.loss_fn = nn.MSELoss()

    def forward(self, x):
        return self.model(x)

    def training_step(self, batch, batch_idx):
        x, y = batch
        loss = self.loss_fn(self(x), y)
        self.log("train_loss", loss, on_step=False, on_epoch=True, prog_bar=True)
        return loss

    def validation_step(self, batch, batch_idx):
        x, y = batch
        self.log("val_loss", self.loss_fn(self(x), y), prog_bar=True)

    def configure_optimizers(self):
        return torch.optim.SGD(self.parameters(), lr=self.hparams.lr)

trainer = L.Trainer(max_epochs=5, accelerator="cpu", logger=False, enable_checkpointing=False)
trainer.fit(ToyModel(), datamodule=ToyData())
```

`val_loss` doit descendre vers 0. Les deux seules nouveautés de `lit.py` par rapport à ce jouet : les métriques `torchmetrics` (exercice 2) et, dans `train.py`, les callbacks (exercice 3).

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

Tu dois retrouver les effectifs de train et de val du #3, puis des lots de forme `(128, 3, 224, 224)` et `(128,)`.

**Questions :**
- Pourquoi créer les datasets dans `setup` plutôt que dans `__init__` ? (Indice : en #5, un processus par GPU.)
- Qu'apporte une classe par rapport à la fonction `make_loaders` du #3 ? Pense à qui d'autre aura besoin des mêmes données (#5, #6).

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

Attendu : `torch.Size([2, 5])`, `lr` et `pretrained` dans `hparams`, un `AdamW`. Si `python` était ouvert avant tes modifications, relance-le : il garde l'ancienne version du fichier.

Une métrique `torchmetrics` garde des compteurs internes : `update(preds, labels)` ajoute un lot, `compute()` calcule sur tout ce qui a été accumulé, `reset()` remet à zéro. Passer l'objet à `self.log` laisse Lightning appeler `compute` et `reset` en fin d'époque.

**Questions :**
- Dans ton `training_step`, où sont passés `.to(device)`, `zero_grad`, `backward` et `step` ?
- Et `model.train()`, `model.eval()`, `torch.no_grad()` ?
- `self.log("val_acc", self.val_acc)` passe l'objet métrique, pas un nombre. Qu'est-ce que ça change par rapport à `self.log("val_acc", self.val_acc(preds, labels))` ? (Indice : la valeur d'un lot, ou celle de toute l'époque.)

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

Pièges rencontrés :
- `MisconfigurationException: No supported gpu backend found!` : ce n'est pas ton code, le conteneur a perdu l'accès aux GPU (`nvidia-smi` y affiche `Failed to initialize NVML: Unknown Error`). Si `nvidia-smi` marche sur le serveur : `docker compose up -d --force-recreate train` (terminal SSH), puis *Reload Window*.
- Les avertissements `Checkpoint directory ... exists and is not empty` et `log_every_n_steps` sont sans gravité.
- Avec `LIMIT_BATCHES`, l'accuracy équilibrée est très basse : `torchmetrics` compte 0 pour une classe absente des lots (au #3, c'était `nan`). Calcule ce qu'elle vaut si seul `car` est présent.

**Questions :**
- À quoi sert la *sanity check* ? Pourquoi l'accuracy équilibrée qu'elle affiche n'a-t-elle aucun sens ici ? (Même piège que `LIMIT_BATCHES` au #3.)
- `ModelCheckpoint` surveille l'accuracy équilibrée, `EarlyStopping` la perte de val. Pourquoi pas la même grandeur ? Que se passerait-il avec `patience=0` ?
- Que vérifie `fast_dev_run`, et que ne vérifie-t-il pas ?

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

`tail -f` ne s'arrête jamais seul : `Ctrl+C` le quitte sans arrêter l'entraînement. La barre de progression se réécrit sur la même ligne, donc le log est peu lisible : les valeurs de chaque époque sont dans `lightning_logs/version_<n>/metrics.csv`. Pendant ce temps, `watch -n 1 nvidia-smi` montre l'utilisation du GPU en continu (un relevé unique peut tomber sur un moment creux).

Pièges rencontrés :
- La mémoire affichée par `nvidia-smi` semble pleine dans les deux cas : PyTorch garde la mémoire libérée en réserve. Pour la vraie mesure, affiche en fin d'entraînement `torch.cuda.max_memory_allocated() / 1e9` (le pic en Go).
- Les valeurs de la barre de progression sont celles de la **dernière** époque, pas du meilleur modèle gardé par `ModelCheckpoint`. Les scores définitifs viennent de l'exercice 5.
- Vérifie qu'un seul entraînement tourne à la fois (`ps aux | grep train.py`) : deux en même temps se partagent le GPU et faussent les durées.

**Questions :**
- Qu'est-ce qui est calculé en 16 bits, et qu'est-ce qui reste en 32 bits ?
- Quel gain de temps par époque ? De mémoire GPU ? Le score change-t-il ?
- Si le gain de temps est faible, qu'est-ce qui pourrait limiter la vitesse, à part le GPU ? (Regarde l'utilisation du GPU dans `nvidia-smi`.)
- `EarlyStopping` s'est-il déclenché ? À quelle époque ?

---

## 5. Le bilan

Complète la fin de `main` dans [train.py](train.py) (réévaluation du meilleur modèle et affichage).

Pour la mettre au point sans réentraîner : `MAX_EPOCHS = 0` le temps des essais, et `ckpt_path=OUT_DIR / "best.ckpt"` au lieu de `"best"`. Sans entraînement, le `Trainer` ne connaît pas de " meilleur " modèle : il faut lui donner le fichier de l'entraînement précédent. Remets ensuite `MAX_EPOCHS = 10`.

Tu peux valider plusieurs checkpoints à la suite (renommés `best_32.ckpt` et `best_16.ckpt`, par exemple) avec une boucle, plutôt que de dupliquer les `print`.

| | #3 PyTorch | #4 `32-true` | #4 `16-mixed` |
|---|---:|---:|---:|
| Époques effectuées | | | |
| Durée d'une époque | | | |
| Mémoire GPU (pic) | | | |
| Accuracy val | | | |
| Accuracy équilibrée val | | | |
| Rappel `car` / `truck` / `bus` / `motor` / `bike` | | | |

Puis remplis la correspondance avec ta boucle du #3 :

| #3 : ce que tu écrivais | #4 : qui s'en charge |
|---|---|
| `make_loaders()` | |
| `device = ...`, `.to(device)` | |
| `build_model`, `CrossEntropyLoss`, `AdamW` | |
| `for epoch in range(EPOCHS)` | |
| `model.train()` / `model.eval()`, `torch.no_grad()` | |
| `zero_grad()`, `backward()`, `step()` | |
| `total_loss += ...`, `n += ...` | |
| matrice de confusion, rappels, accuracy équilibrée | |
| `print(f"Époque ...")` | |
| `if ... > best: torch.save(...)` | |
| `torch.load("best.pt")` puis `evaluate` | |

**Questions :**
- Les scores du #3 et du #4 ne sont pas identiques au dixième près. Est-ce grave ? D'où vient la différence ?
- Qu'est-ce que Lightning t'a fait gagner ? Qu'est-ce qui est devenu moins visible ?
