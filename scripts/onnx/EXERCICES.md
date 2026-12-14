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

Plusieurs `--config` s'empilent : chacun écrase les valeurs du précédent. Une option en ligne de commande (`--trainer.max_epochs 2`) écrase tout.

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

**Questions :**

- **Que contient `config.yaml` dans le dossier du run, et à quoi sert-il dans 3 mois ?**

  Il contient tous les paramètres utilisés pour cet entraînement (la somme de toutes les configs empilées), et peut être réutilisé comme entrée de `cli.py` :

  ```bash
  python scripts/lightning/cli.py fit --config /work/models/cli/lightning_logs/version_<n>/config.yaml
  ```

- **Comment lancer un entraînement avec `lr: 0.0003` sans modifier `base.yaml` ? Donne deux façons.**

  1. Un petit YAML qui ne contient que `model:` / `lr: 0.0003`, ajouté après `base.yaml` :
     `--config configs/base.yaml --config configs/lr_faible.yaml`
  2. L'option en ligne de commande : `--model.lr 0.0003`

- **Pourquoi `LightningCLI` a-t-il besoin que les paramètres de `__init__` soient typés (`lr: float`) ?**

  Les valeurs arrivent sous forme de texte. Le type sert à `LightningCLI` pour deux choses :
  - **convertir** chaque valeur : `"0.0003"` en `float`, `"/work/data/crops"` en `Path` ;
  - **vérifier** dès le lancement : `--model.lr abc` est refusé tout de suite, avant de charger les données ou d'occuper le GPU.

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

Si `dynamo=False` est refusé (`unexpected keyword argument`), ta version de `torch` est ancienne : retire-le.

### La normalisation dans le fichier

Au #7, DeepStream prépare les images avant ton modèle avec **un seul facteur d'échelle** pour les 3 canaux (`net-scale-factor`). Il ne sait pas diviser chaque canal par un écart-type différent (`STD = [0.229, 0.224, 0.225]`).

On met donc la normalisation **dans** le fichier ONNX : c'est `NormalizedModel` (fourni, dans [export.py](../../src/trafic/export.py)). Le fichier reçoit des images en 0...1, et DeepStream n'aura qu'à diviser par 255.

### À faire

Complète `export_onnx` et `run_onnx` dans [src/trafic/export.py](../../src/trafic/export.py), puis `test_onnx_matches_pytorch` dans [tests/test_export.py](../../tests/test_export.py) :

```bash
pytest -v
```

**Questions :**

- **Pourquoi la normalisation est-elle dans le fichier ONNX, et pas faite par DeepStream ?**

  Parce que DeepStream ne normalise qu'avec la même valeur pour les 3 canaux : un seul facteur d'échelle, `net-scale-factor`.

- **Que se passerait-il sans `dynamic_axes` ? Et si on exportait le modèle en mode `train()` ?**

  - **Sans `dynamic_axes`** : on ne pourrait avoir qu'un lot de 1.
  - **En mode `train()`** : les poids ne changeraient pas, mais la BatchNorm serait calée sur les valeurs du lot en cours. La prédiction d'une image dépendrait des autres images du lot, et avec une seule image le résultat serait faux.

- **Pourquoi `register_buffer` pour `mean` et `std`, plutôt que de simples attributs `self.mean = ...` ?**

  `register_buffer` déclare `mean` et `std` comme faisant partie du modèle, sans être appris. Ils suivent `.to("cuda")`, ils sont sauvegardés avec le modèle et ils sont écrits dans le fichier ONNX. Un simple attribut resterait sur CPU et ne serait pas sauvegardé.

---

## 3. Exporter le meilleur modèle et vérifier

Quand l'entraînement de l'exercice 1 est fini, complète la fin de `main` dans [export.py](export.py) (la comparaison), puis :

```bash
python scripts/onnx/export.py
```

Résultat attendu : un écart maximal de l'ordre de 1e-5 (sous 1e-4), 100 % de classes identiques, et la même accuracy pour PyTorch et ONNX.

**Résultat obtenu :**

```
Écart maximal entre les logits PyTorch et ONNX : 1.26e-05
Images où PyTorch et ONNX donnent la même classe : 100.0%
Accuracy PyTorch sur 256 images de val : 89.8%
Accuracy ONNX sur 256 images de val : 89.8%
```

**Questions :**

- **L'écart n'est pas exactement 0. D'où vient-il ? Est-ce un problème ?**

  - **D'où il vient** : les calculs en `float32` sont arrondis à chaque opération, et onnxruntime et PyTorch n'enchaînent pas les opérations exactement dans le même ordre (algorithmes de convolution différents, opérations fusionnées). Les arrondis s'accumulent donc différemment.
  - **Est-ce un problème ?** Non. 1e-5, c'est négligeable devant les écarts entre logits, qui sont de l'ordre de l'unité. La preuve : 100 % des classes sont identiques.

- **Pourquoi vérifier sur de vraies images de val, en plus du test sur des images aléatoires ?**

  - **Le vrai modèle** : le test utilisait un modèle non entraîné (`pretrained=False`, poids aléatoires). Ici, on vérifie le fichier qu'on va réellement livrer, avec les poids appris.
  - **La vraie chaîne de préparation des images** : on vérifie que la normalisation intégrée au fichier correspond bien à celle du DataLoader (mêmes `MEAN` et `STD`). Une erreur sur ces valeurs passerait inaperçue avec des images aléatoires, mais ferait chuter l'accuracy ici.

- **Pourquoi tirer les images au hasard plutôt que de prendre les 256 premières ?**

  Parce que les images sont rangées par classe : les 256 premières seraient probablement toutes des `car`.

---

## Bonus : DDP sur 2 GPU

Un entraînement sur 2 GPU, uniquement par la ligne de commande :

```bash
python scripts/lightning/cli.py fit --config configs/base.yaml --trainer.devices 2 --trainer.strategy ddp
```

Compare la durée d'une époque avec l'exercice 1. Observe aussi ce qui s'affiche en double au démarrage.

**Résultat obtenu :**

| | 1 GPU | 2 GPU (DDP) |
|---|---|---|
| Pas par époque | 422 | 211 |
| Durée d'une époque | 29 s | 16 s |
| Métriques de val | référence | identiques (à de petites variations près) |

- **211 pas au lieu de 422** : chaque GPU traite la moitié des données, avec son propre lot de 128 images.
- **16 s au lieu de 29 s** : presque deux fois plus rapide, mais pas tout à fait. À chaque pas, les deux GPU doivent synchroniser leurs gradients (*all-reduce*) avant de mettre à jour les poids, et cette communication a un coût. La val et le chargement des données ne sont pas parfaitement divisés par deux non plus.
- **Mêmes métriques** : DDP change la vitesse, pas le modèle obtenu.

**Questions :**

- **Avec `batch_size: 128` et 2 GPU, combien d'images par pas d'optimisation ? Faudrait-il changer `lr` ?**

  `batch_size` est **par GPU** : chaque GPU traite son lot de 128 images et les gradients sont moyennés, soit **256 images par pas**. Avec un lot deux fois plus grand, on peut essayer d'augmenter `lr`, jusqu'à x2 d'après la règle linéaire (`0.002`). C'est à vérifier par une expérience : ici, les résultats sont restés bons sans rien changer.

- **Pourquoi les métriques de val restent-elles justes alors que chaque GPU ne voit que la moitié de la val ?**

  Les métriques `torchmetrics` accumulent des compteurs (bonnes réponses, total par classe). En fin d'époque, les compteurs des deux GPU sont additionnés, puis la métrique est calculée une seule fois : le résultat est exactement celui qu'on aurait sur 1 GPU.

  Exception : `val_loss`, un simple tenseur, n'est synchronisé qu'avec `self.log(..., sync_dist=True)`.
