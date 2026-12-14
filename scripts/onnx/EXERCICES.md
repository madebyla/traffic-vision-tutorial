# #5 : Configurations YAML et export ONNX

Objectif : deux choses pour préparer la suite.

1. Lancer l'entraînement depuis un fichier YAML, sans toucher au code. Au #6, chaque expérience MLflow sera un petit YAML.
2. Exporter le meilleur modèle au format ONNX, celui que DeepStream (#7) sait charger, et vérifier qu'il donne exactement les mêmes sorties que PyTorch.

La partie YAML (`LightningCLI`) est **fournie** : on apprend à s'en servir. L'exercice porte sur l'export.

| Fichier | Rôle |
|---|---|
| [scripts/lightning/cli.py](../lightning/cli.py) | lancement par `LightningCLI` (fourni) |
| [configs/base.yaml](../../configs/base.yaml), [configs/essai_rapide.yaml](../../configs/essai_rapide.yaml) | les réglages (fournis) |
| [src/trafic/export.py](../../src/trafic/export.py) | `NormalizedModel` (fourni), `export_onnx` et `run_onnx` |
| [tests/test_export.py](../../tests/test_export.py) | le test de l'export |
| [export.py](export.py) | export du meilleur modèle et vérification sur la val |

`lit.py`, `data.py` et `model.py` ne changent pas.

> **Rouvrir le projet dans le Dev Container** : `F1` -> *Remote-SSH: Connect to Host...* -> le serveur ; *File -> Open Folder...* -> `~/traffic-vision-tutorial` ; `F1` -> *Dev Containers: Reopen in Container*. En bas à gauche doit s'afficher `Dev Container: traffic-vision-tutorial`. Les fois suivantes : *File -> Open Recent* -> l'entrée `[Dev Container]`.

---

## 1. `LightningCLI` : l'entraînement depuis un YAML (fourni)

### Le principe

Au #4, les réglages étaient des constantes en haut de `train.py`. `LightningCLI` les sort du code. Il lit les paramètres de `__init__` de tes classes (`lr: float`, `batch_size: int`, `root: Path`...) et en fait des options, qu'on règle dans un YAML ou en ligne de commande. C'est pour ça que les paramètres de `LitClassifier` et de `VehicleDataModule` sont typés.

Le YAML a une section par objet créé :

```yaml
trainer:        # -> L.Trainer(accelerator="gpu", max_epochs=10, ...)
  max_epochs: 10
model:          # -> LitClassifier(lr=0.001, pretrained=True)
  lr: 0.001
data:           # -> VehicleDataModule(batch_size=128, ...)
  batch_size: 128
```

Un objet complet (un logger, un callback) s'écrit avec sa classe et ses arguments :

```yaml
logger:
  class_path: lightning.pytorch.loggers.CSVLogger   # la classe à créer
  init_args:                                        # ses arguments
    save_dir: /work/models/cli
```

Plusieurs `--config` s'empilent : chacun écrase les valeurs du précédent. Une option en ligne de commande (`--trainer.max_epochs 2`) écrase tout. Une expérience = un petit YAML qui ne contient que ce qui change. Attention : une **liste** (les `callbacks`) est remplacée, pas complétée.

### À faire

Vérifie d'abord que la bibliothèque dont `LightningCLI` a besoin est dans l'image :

```bash
pip list | grep -i jsonargparse
```

Si rien ne s'affiche, arrête-toi là et préviens : il faudra l'ajouter à l'image.

a) Lis [configs/base.yaml](../../configs/base.yaml) et retrouve chaque réglage de ton `train.py` du #4.

b) Affiche la configuration complète, sans rien lancer :

```bash
python scripts/lightning/cli.py fit --config configs/base.yaml --print_config
```

Tu y vois aussi toutes les valeurs par défaut que tu n'as pas écrites.

c) Un essai rapide, en empilant deux YAML :

```bash
python scripts/lightning/cli.py fit --config configs/base.yaml --config configs/essai_rapide.yaml
```

d) L'entraînement complet, en arrière-plan (environ 5 minutes) :

```bash
nohup python scripts/lightning/cli.py fit --config configs/base.yaml > /work/models/train_cli.log 2>&1 &
```

Pendant qu'il tourne, passe à l'exercice 2. À la fin, regarde `/work/models/cli/lightning_logs/version_<n>/config.yaml`.

Le log s'arrête avant `max_epochs` sans aucun message ? C'est `EarlyStopping` : il arrête sans prévenir (Lightning n'écrit `max_epochs=10 reached` que s'il va au bout). Pour savoir s'il tourne encore : `ps aux | grep cli.py`. Les métriques de chaque époque sont dans `version_<n>/metrics.csv`.

**Questions :**
- (+) Que contient `config.yaml` dans le dossier du run, et à quoi sert-il dans 3 mois ?
- (+) Comment lancer un entraînement avec `lr: 0.0003` sans modifier `base.yaml` ? Donne deux façons.
- Pourquoi `LightningCLI` a-t-il besoin que les paramètres de `__init__` soient typés (`lr: float`) ? (Indice : sur la ligne de commande, `0.0003` arrive comme du texte. Et que se passe-t-il avec `--model.lr abc` ?)

---

## 2. L'export ONNX

### Le principe

Un fichier ONNX contient **le graphe de calcul** du modèle (les opérations, dans l'ordre) et **ses poids**. Il ne dépend plus de Python ni de PyTorch : TensorRT, DeepStream ou `onnxruntime` savent l'exécuter.

L'export fait passer **un exemple d'entrée** dans le modèle et enregistre chaque opération rencontrée. D'où deux conséquences :

- la forme de l'exemple fige celle du fichier, sauf les dimensions déclarées variables (`dynamic_axes`) : ici la taille du lot, pour que DeepStream puisse envoyer 1 véhicule ou 16 ;
- le modèle doit être en `eval()` : c'est ce comportement (BatchNorm figée) qui est enregistré.

Un exemple sur un autre modèle, à coller dans `python` :

```python
import numpy as np, onnxruntime as ort, torch
from torch import nn

model = nn.Sequential(nn.Linear(4, 8), nn.ReLU(), nn.Linear(8, 2)).eval()
example = torch.rand(1, 4)
torch.onnx.export(model, example, "/tmp/toy.onnx", input_names=["x"], output_names=["y"],
                  dynamic_axes={"x": {0: "batch"}, "y": {0: "batch"}}, opset_version=17, dynamo=False)

session = ort.InferenceSession("/tmp/toy.onnx", providers=["CPUExecutionProvider"])
x = torch.rand(5, 4)                                  # un lot de 5, alors que l'exemple en avait 1
y_onnx = session.run(None, {"x": x.numpy()})[0]
with torch.no_grad():
    y_torch = model(x).numpy()

np.abs(y_onnx - y_torch).max()                        # de l'ordre de 1e-7
```

Dans `python` (`>>>`), la **ligne vide** après le bloc `with` est obligatoire : elle dit à l'interpréteur que le bloc est fini. Sans elle, `SyntaxError`, et **tout** le bloc est refusé (d'où un `NameError: y_torch` ensuite). Si ça arrive, retape le bloc `with`, Entrée sur la ligne vide, puis la dernière ligne.

Si `dynamo=False` est refusé (`unexpected keyword argument`), ta version de `torch` est ancienne : retire-le.

Les arguments de `torch.onnx.export` :

| Argument | Rôle |
|---|---|
| `model` | le modèle à exporter, en `eval()` |
| `example` | une entrée d'exemple : ses valeurs n'importent pas, sa **forme** fige celle du fichier |
| `"/tmp/toy.onnx"` | le fichier produit |
| `input_names` / `output_names` | les noms des entrées et sorties, pour appeler le modèle (`{"x": ...}`) ; sinon ONNX invente `input.1` |
| `dynamic_axes` | les dimensions libres : `{0: "batch"}` = la taille du lot peut varier |
| `opset_version` | la version de la liste d'opérations ONNX ; le lecteur (onnxruntime, TensorRT) doit la connaître |
| `dynamo=False` | l'exporteur classique, par traçage, celui qui comprend `dynamic_axes` |

Pourquoi un fichier, et pas un objet Python renvoyé par une fonction ? Le fichier **est** le produit : DeepStream le chargera dans un autre conteneur, sans Python ni PyTorch. Et le test relit ce fichier depuis le disque, comme le fera DeepStream.

### La normalisation dans le fichier

Au #7, DeepStream prépare les images avant ton modèle avec **un seul facteur d'échelle** pour les 3 canaux (`net-scale-factor`). Il ne sait pas diviser chaque canal par un écart-type différent (`STD = [0.229, 0.224, 0.225]`).

On met donc la normalisation **dans** le fichier ONNX : c'est `NormalizedModel` (fourni, dans [export.py](../../src/trafic/export.py)). Le fichier reçoit des images en 0...1, et DeepStream n'aura qu'à diviser par 255.

### À faire

Complète `export_onnx` et `run_onnx` dans [src/trafic/export.py](../../src/trafic/export.py), puis `test_onnx_matches_pytorch` dans [tests/test_export.py](../../tests/test_export.py) :

```bash
pytest -v
```

Résultat attendu : 4 tests `PASSED`. Les avertissements de `test_lit.py` (`GPU available but not used`, `tensorboardX`, `num_workers`) sont normaux : ce test tourne exprès sur CPU, avec peu de workers.

**Questions :**
- (+) Pourquoi la normalisation est-elle dans le fichier ONNX, et pas faite par DeepStream ?
- (+) Que se passerait-il sans `dynamic_axes` ? Et si on exportait le modèle en mode `train()` ? (Indice : les poids ne changent pas. Avec quelle moyenne et quelle variance une BatchNorm normalise-t-elle en `train` ?)
- Pourquoi `register_buffer` pour `mean` et `std`, plutôt que de simples attributs `self.mean = ...` ? (Indice : que devient `self.mean` après `model.to("cuda")` ? Est-il dans le `state_dict` ?)

---

## 3. Exporter le meilleur modèle et vérifier

Quand l'entraînement de l'exercice 1 est fini, complète la fin de `main` dans [export.py](export.py) (la comparaison), puis :

```bash
python scripts/onnx/export.py
```

Résultat attendu : un écart maximal de l'ordre de 1e-5 (sous 1e-4), 100 % de classes identiques, et la même accuracy pour PyTorch et ONNX. Affiche chaque valeur avec une phrase, par exemple :

```
Écart maximal entre les logits PyTorch et ONNX : ...e-05
Images où PyTorch et ONNX donnent la même classe : ...%
Accuracy PyTorch sur 256 images de val : ...%
Accuracy ONNX sur 256 images de val : ...%
```

**Questions :**
- (+) L'écart n'est pas exactement 0. D'où vient-il ? Est-ce un problème ?
- (+) Pourquoi vérifier sur de vraies images de val, en plus du test sur des images aléatoires ? (Indice : avec quel modèle le test a-t-il été fait ? Et qui prépare les images ici ?)
- Pourquoi tirer les images au hasard plutôt que de prendre les 256 premières ?

---

## Bonus : DDP sur 2 GPU

`base.yaml` enregistre toujours le checkpoint sous le même nom : ce run va **écraser** `/work/models/cli/best.ckpt`, celui que tu viens d'exporter. Garde-le d'abord :

```bash
cp /work/models/cli/best.ckpt /work/models/cli/best_1gpu.ckpt
```

Un entraînement sur 2 GPU, uniquement par la ligne de commande :

```bash
python scripts/lightning/cli.py fit --config configs/base.yaml --trainer.devices 2 --trainer.strategy ddp
```

Note dans le tableau, pour 1 GPU (exercice 1) puis 2 GPU :

| | 1 GPU | 2 GPU (DDP) |
|---|---|---|
| Pas par époque (barre de progression) | | |
| Durée d'une époque | | |
| Métriques de val en fin d'entraînement | | |

Observe aussi ce qui s'affiche en double au démarrage (`GLOBAL_RANK`), et lis les avertissements de Lightning pendant la val : l'un d'eux concerne `self.log`.

**Questions :**
- (+) Avec `batch_size: 128` et 2 GPU, combien d'images par pas d'optimisation ? Faudrait-il changer `lr` ? (Indice : regarde le nombre de pas par époque.)
- Pourquoi les métriques de val restent-elles justes alors que chaque GPU ne voit que la moitié de la val ? Est-ce vrai pour toutes les valeurs enregistrées avec `self.log` ?
