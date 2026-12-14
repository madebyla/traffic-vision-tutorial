# #6 : Suivi d'expériences MLflow

Objectif : que chaque entraînement laisse une trace complète (réglages, courbes, config, modèle ONNX) dans MLflow, puis s'en servir pour répondre à une vraie question :

> **La pondération des classes aide-t-elle les classes rares (`motor`, `bus`), et à quel prix pour `car` ?**

| Fichier | Rôle |
|---|---|
| [configs/mlflow.yaml](../../configs/mlflow.yaml) | le logger MLflow, à empiler sur `base.yaml` (exercice 1) |
| [src/trafic/tracking.py](../../src/trafic/tracking.py) | `MlflowSaveConfigCallback` (fourni) et `log_onnx` (exercice 2) |
| [scripts/lightning/cli.py](../lightning/cli.py) | le lancement du #5, qui appelle maintenant `log_onnx` après `fit` (fourni) |
| [src/trafic/data.py](../../src/trafic/data.py) | `class_weights` (exercice 3) |
| [src/trafic/lit.py](../../src/trafic/lit.py) | la perte pondérée et `sync_dist` (exercice 3) |
| [tests/test_data.py](../../tests/test_data.py) | `test_class_weights` (fourni) |
| [class_weights.py](class_weights.py) | affiche les poids à recopier (fourni) |
| [configs/poids_classes.yaml](../../configs/poids_classes.yaml) | l'expérience " pondération " (exercice 3) |

---

## 1. MLflow et `MLFlowLogger`

### Le principe

MLflow range les entraînements dans une base, consultable dans une interface web :

| Mot | Ce que c'est | Ici |
|---|---|---|
| **expérience** | un dossier qui regroupe des runs comparables | `vehicle_classifier` |
| **run** | un entraînement | `reference`, `ponderation` |
| **paramètre** | un réglage, une valeur fixe par run | `lr`, `pretrained`, `class_weights` |
| **métrique** | un nombre, qui peut évoluer (une valeur par époque) | `val_loss`, `val_balanced_acc`, `val_recall_motor`... |
| **artefact** | un fichier attaché au run | `config.yaml`, le modèle ONNX |

Le serveur MLflow tourne dans le conteneur `mlflow`. Depuis le conteneur `train`, il s'appelle `http://mlflow:5000` (déjà dans la variable `MLFLOW_TRACKING_URI`). L'interface s'ouvre sur le PC : onglet *Ports* de VS Code -> le lien du port 5000.

Un exemple à coller dans `python` (la ligne vide après le bloc `with` est obligatoire) :

```python
import mlflow

mlflow.set_tracking_uri("http://mlflow:5000")    # l'adresse du serveur
mlflow.set_experiment("essais")                   # créée si elle n'existe pas
with mlflow.start_run(run_name="jouet"):
    mlflow.log_param("lr", 0.01)
    for step in range(5):
        mlflow.log_metric("loss", 1 / (step + 1), step=step)    # une valeur par pas : une courbe
    mlflow.log_text("bonjour", "notes.txt")                     # un artefact

```

Dans l'interface : expérience `essais` -> run `jouet` -> *Overview* (paramètres, dernière valeur des métriques), *Model metrics* (la courbe), *Artifacts* (`notes.txt`).

Lightning fait la même chose avec `MLFlowLogger` : `self.log(...)` devient `log_metric`, `save_hyperparameters()` devient `log_param`. Il passe par un `MlflowClient` (`trainer.logger.experiment`), la version " objet " de `mlflow`, qui demande le numéro du run à chaque appel :

```python
client = mlflow.MlflowClient()
client.log_metric(run_id, "loss", 0.5)    # au lieu de mlflow.log_metric("loss", 0.5) dans un with start_run
```

### À faire

a) Complète [configs/mlflow.yaml](../../configs/mlflow.yaml), puis vérifie que le logger a bien changé, sans rien lancer :

```bash
python scripts/lightning/cli.py fit --config configs/base.yaml --config configs/mlflow.yaml --print_config | grep -A 12 "logger:"
```

Résultat attendu : `class_path: lightning.pytorch.loggers.MLFlowLogger`, et ni `save_dir: /work/models/cli` ni autre argument du `CSVLogger`.

b) Un essai rapide, en empilant trois YAML, avec un nom de run :

```bash
python scripts/lightning/cli.py fit --config configs/base.yaml --config configs/mlflow.yaml --config configs/essai_rapide.yaml --trainer.logger.init_args.run_name essai
```

À la fin, le message `log_onnx : pas encore écrit` est normal (exercice 2). Dans l'interface : expérience `vehicle_classifier` -> run `essai`. Tu dois y trouver les paramètres (`lr`, `pretrained`, `class_weights`), les métriques (`train_loss`, `val_*`) et l'artefact `config.yaml`.

**(+) Où retrouver chaque élément dans le run ?**

| Élément | Ici | Où dans l'interface |
|---|---|---|
| expérience | `vehicle_classifier` | colonne de gauche *Experiments* |
| run | `essai` | une ligne du tableau des runs de l'expérience |
| paramètre | `lr`, `pretrained`, `class_weights` | onglet *Overview* -> *Parameters* |
| métrique | `train_loss`, `val_loss`, `val_balanced_acc`, `val_recall_<classe>` | *Overview* (dernière valeur), *Model metrics* (courbes) |
| artefact | `config.yaml` (la config finale, pour rejouer le run) | onglet *Artifacts* |

Paramètre : un réglage choisi avant l'entraînement, une seule valeur par run.
Métrique : un résultat mesuré pendant l'entraînement, une valeur par époque, donc une courbe.

**Pourquoi `http://mlflow:5000` dans le YAML et `localhost` dans le navigateur ?**

Ce n'est pas la même machine qui pose la question :
- le code d'entraînement tourne dans le conteneur `train`. Le nom `mlflow` y est traduit par le DNS interne de Docker Compose, qui donne l'adresse du conteneur `mlflow` sur le réseau du projet, port 5000. Ce nom n'existe nulle part ailleurs, même pas sur le serveur ;
- le navigateur tourne sur le PC. Il passe par deux transferts de port : VS Code (`localhost` du PC -> serveur, onglet *Ports*), puis Docker (`127.0.0.1:${MLFLOW_PORT}` du serveur -> port 5000 du conteneur `mlflow`, ligne `ports:` de `docker-compose.yml`).

**Où sont stockés les runs ? Que deviennent-ils après `docker compose down` ?**

Dans `${WORK_HOST_DIR}/mlflow` sur le disque du serveur, monté dans le conteneur sous `/mlflow`. Deux parties (la commande `mlflow server`) :
- `mlflow.db` (`--backend-store-uri sqlite:///...`) : une base SQLite avec les expériences, les runs, les paramètres et les métriques ;
- `artifacts/` (`--artifacts-destination`) : les fichiers (`config.yaml`, puis les modèles ONNX).

`docker compose down` supprime les conteneurs, pas ce dossier du serveur : les runs sont toujours là au redémarrage. Sans ce montage, ils seraient dans le conteneur et disparaîtraient avec lui.

---

## 2. Le modèle ONNX dans le run

### Le principe

Un run doit permettre de retrouver **le modèle qu'il a produit**. Or `base.yaml` écrit toujours le même `/work/models/cli/best.ckpt` : le run suivant l'écrase. On exporte donc le meilleur checkpoint en ONNX **juste après `fit`, dans le même processus**, et on l'envoie au run. C'est ce que fait `log_onnx`, appelée par `cli.py` après chaque `fit`.

Le run garde aussi `best_val_balanced_acc`, le score du checkpoint exporté : les métriques que MLflow affiche dans le tableau des runs sont celles de la **dernière** époque, pas de la meilleure.

### À faire

Complète `log_onnx` dans [src/trafic/tracking.py](../../src/trafic/tracking.py) (en t'aidant de `scripts/onnx/export.py` du #5), puis relance l'essai rapide sous un autre nom :

```bash
python scripts/lightning/cli.py fit --config configs/base.yaml --config configs/mlflow.yaml --config configs/essai_rapide.yaml --trainer.logger.init_args.run_name essai_onnx
```

Résultat attendu : plus de message `pas encore écrit` ; dans le run `essai_onnx`, l'artefact `onnx/vehicle_classifier.onnx` (environ 45 Mo) et la métrique `best_val_balanced_acc`. Une copie locale est dans `/work/models/mlflow/<run_id>/`.

Les runs d'essai peuvent ensuite être supprimés dans l'interface (case à cocher -> *Delete*), pour garder une expérience lisible.

**Questions :**

**(+) Pourquoi exporter juste après `fit`, dans le même processus ?**

Tous les runs écrivent leur meilleur modèle au même endroit : `/work/models/cli/best.ckpt` (`dirpath` et `filename` dans `base.yaml`). Chaque run écrase donc celui du run précédent.

Si on exportait à la fin avec `scripts/onnx/export.py`, on n'aurait que le modèle du dernier run (`ponderation`). Celui de `reference` serait perdu, et rien ne relierait le fichier ONNX à son run.

En exportant juste après `fit`, le `best.ckpt` est encore celui du run en cours : chaque run garde son propre modèle dans MLflow, avec son score (`best_val_balanced_acc`).

**Pourquoi `log_onnx` ne fait-il rien quand `trainer.is_global_zero` est faux ? (Indice : le bonus DDP du #5.)**

En DDP, le script tourne dans un processus par GPU, et chacun exécute `log_onnx` après `fit`. Sans ce test :
- l'ONNX serait exporté et envoyé deux fois dans le même run ;
- sur les autres rangs, le logger est factice (Lightning n'écrit dans MLflow que depuis le rang 0) : pas de vrai `run_id`, donc une erreur.

On ne garde donc que le processus de rang 0 (`is_global_zero`), le seul qui parle à MLflow.

---

## 3. La pondération des classes

### Le principe

Le train est déséquilibré, même plafonné : `car` et `truck` ont 20 000 images, les classes rares beaucoup moins. Chaque image compte autant dans la perte, donc le modèle apprend surtout les classes nombreuses (au #5 : `val_acc` autour de 91 %, mais `val_balanced_acc` nettement plus bas).

La **perte pondérée** donne un poids à chaque classe : une erreur sur une moto coûte plus cher qu'une erreur sur une voiture. Poids classique : `N / (K x n_classe)` (1 si toutes les classes ont la même taille ; une classe deux fois plus rare pèse deux fois plus).

```python
import torch
from torch import nn

logits = torch.tensor([[2.0, 0.0], [2.0, 0.0]])    # 2 images, le modèle répond " classe 0 " pour les deux
labels = torch.tensor([0, 1])                       # la 2e était de la classe 1 : une erreur
nn.CrossEntropyLoss()(logits, labels)                                     # chaque image compte pareil
nn.CrossEntropyLoss(weight=torch.tensor([1.0, 5.0]))(logits, labels)      # l'erreur sur la classe 1 pèse 5 fois plus
```

### À faire

a) Complète `class_weights` dans [src/trafic/data.py](../../src/trafic/data.py). Le test est fourni :

```bash
pytest -v
```

Résultat attendu : tous les tests `PASSED`, dont `test_class_weights`.

b) Dans [src/trafic/lit.py](../../src/trafic/lit.py) : la perte pondérée quand `class_weights` est donné, et `sync_dist=True` sur `val_loss` (les deux `TODO (#6, exercice 3)`). Relance `pytest -v` : `test_fast_dev_run` doit toujours passer (sans pondération).

c) Les poids à recopier :

```bash
python scripts/mlflow/class_weights.py
```

Résultat attendu : `car` et `truck` sous 1, les classes rares au-dessus. Recopie la ligne affichée dans [configs/poids_classes.yaml](../../configs/poids_classes.yaml), puis vérifie :

```bash
python scripts/lightning/cli.py fit --config configs/base.yaml --config configs/mlflow.yaml --config configs/poids_classes.yaml --print_config | grep -A 6 "class_weights"
```

**Questions :**
**(+) Que change la pondération pendant l'entraînement ? Qu'est-ce qui ne change pas (les données, les images vues à chaque époque) ?**

Pendant l'entrainement, la perte sera d'autant plus forte si on se trompe sur une classe peu représentée, mais le reste ne change pas.
Une perte plus forte donne un gradient plus fort, donc des mises à jour des poids plus grandes en direction de la classe rare. 
Le modèle " s'occupe " davantage des motos. 

Ce qui ne change pas : les données. Mêmes images, même nombre d'images par époque, même tirage aléatoire, mêmes augmentations. Seule la façon de compter les erreurs change. (Au contraire, le suréchantillonnage, `WeightedRandomSampler`, montrerait plus souvent les images rares.)

**Pourquoi `val_loss` n'est-elle pas comparable entre un run pondéré et un run non pondéré ? Quelle métrique comparer à la place ?**

Le calcul n'est plus le même donc pas comparable.
On compare plutôt des métriques qui ne dépendent pas de la perte : `val_balanced_acc` (la moyenne des rappels, le critère principal), `val_acc` et les rappels par classe `val_recall_<classe>`.

---

## 4. Comparer deux runs

### À faire

Les deux entraînements complets, l'un après l'autre (environ 10 minutes en tout) :

```bash
nohup sh -c "python scripts/lightning/cli.py fit --config configs/base.yaml --config configs/mlflow.yaml --trainer.logger.init_args.run_name reference && python scripts/lightning/cli.py fit --config configs/base.yaml --config configs/mlflow.yaml --config configs/poids_classes.yaml --trainer.logger.init_args.run_name ponderation" > /work/models/mlflow_runs.log 2>&1 &
```

Pas en parallèle : les deux runs écriraient le même `best.ckpt` en même temps.

Puis, dans l'interface : coche les deux runs -> *Compare*. Les graphiques de `val_recall_motor` et `val_recall_car` (une courbe par run) se trouvent dans l'onglet *Model metrics* de chaque run, ou dans la vue *Chart* de l'expérience.

Remplis le tableau (dernière époque, sauf `best_val_balanced_acc`) :

Valeurs à l'époque du meilleur `val_balanced_acc` (le checkpoint exporté en ONNX), lues dans l'historique MLflow.

```python
import mlflow

client = mlflow.MlflowClient()
exp = client.get_experiment_by_name("vehicle_classifier")
names = ["val_balanced_acc", "val_acc", "val_recall_car", "val_recall_truck", "val_recall_bus", "val_recall_motor", "val_recall_bike"]

for run_name in ["reference", "ponderation"]:
    run = client.search_runs([exp.experiment_id], filter_string=f"tags.mlflow.runName = '{run_name}'")[0]
    hist = {m: {h.step: h.value for h in client.get_metric_history(run.info.run_id, m)} for m in names}
    best_step = max(hist["val_balanced_acc"], key=hist["val_balanced_acc"].get)    # le step du meilleur score
    print(run_name, {m: round(hist[m][best_step], 3) for m in names})
```

| | `reference` | `ponderation` | Écart |
|---|---|---|---|
| Époques (arrêt anticipé ?) | 7 (oui, sur 10) | 8 (oui, sur 10) | |
| `best_val_balanced_acc` | 0.806 | **0.830** | +2,4 pts |
| `val_acc` | **0.894** | 0.863 | -3,1 pts |
| `val_recall_car` | **0.910** | 0.875 | -3,5 pts |
| `val_recall_truck` | **0.841** | 0.795 | -4,6 pts |
| `val_recall_bus` | 0.756 | **0.790** | +3,4 pts |
| `val_recall_motor` | 0.663 | **0.850** | +18,7 pts |
| `val_recall_bike` | **0.860** | 0.842 | -1,8 pts |

**Conclusion** (3 lignes) : la pondération aide-t-elle `motor` et `bus` ? À quel prix pour `car` et pour `val_acc` ?

La pondération aide bien motor et bus, surtout motor qui passe de 0.66 à 0.85 au dernier run mais car et truck baissent de 3 à 5 points.
Forcément, puisque les voitures représentent beaucoup de poid dans la val_acc, 
la reference donne un résultat meilleur, mais de peu.

**Questions**

**(+) Quel modèle choisir pour DeepStream, et selon quel critère ?**

Ça dépend de ce qui coûte le plus cher : une erreur sur n'importe quel véhicule, ou une moto manquée.

| Usage | Critère | Modèle |
|---|---|---|
| Compter les véhicules d'une route (surtout des voitures) | `val_acc` : le nombre total d'erreurs | `reference` (89,4 % contre 86,3 %, soit environ 31 erreurs de moins pour 1 000 véhicules) |
| Repérer les motos, ou traiter toutes les classes à égalité | `val_balanced_acc`, `val_recall_motor` | `ponderation` (motos : 85 % contre 66 %) |

Pour le #7, je prends `ponderation` : la démo doit reconnaître tous les types de véhicules, pas seulement les voitures, et 1 moto sur 3 manquée se verrait à l'écran. Le prix (-3 pts sur les voitures) reste modéré.

Réserve : ces scores viennent de la val, qui a aussi servi à choisir le checkpoint. Ils sont donc un peu optimistes ; la vraie mesure serait sur le split test.

**Un écart de 1 point entre deux runs est-il significatif ?**

Pas forcément. Avec un autre `seed_everything`, le même réglage donne un score un peu différent (initialisation de la dernière couche, ordre des images, augmentations). Pour en être sûr : relancer chaque réglage avec plusieurs graines (3 à 5), puis comparer les moyennes. L'écart n'est significatif que s'il est nettement plus grand que la dispersion d'un même réglage (son écart-type).

Pour les classes rares, la val ne contient que quelques centaines d'images : 1 point de rappel, c'est quelques images seulement.

Un écart entre deux réglages n'est significatif que s'il dépasse nettement le bruit d'une graine à l'autre : on relance chaque réglage avec plusieurs graines, et l'écart des moyennes doit valoir au moins environ 2 fois son incertitude (sigma x sqrt(2/n), avec sigma l'écart-type des scores et n le nombre de graines ; plutôt 2,8 fois avec seulement 3 graines).

---

## Bonus

- Un 3e run, `lr` doublé, sans écrire de nouveau YAML : `--model.lr 0.002 --trainer.logger.init_args.run_name lr_x2`. Mieux, moins bien, ou pareil ?

**`lr_x2`** (base `ponderation`, `lr` = 0,002) : `best_val_balanced_acc` = 0,80 contre 0,83. La courbe de `val_loss` est plus irrégulière (palier, rebond) et son minimum plus haut (~ 0,38 contre ~ 0,36) : des pas trop grands, l'optimiseur rebondit autour du minimum. Les deux runs finissent par remonter : c'est le surapprentissage, que coupe `EarlyStopping`. Une seule graine : à confirmer.

- Model Registry : MLflow peut tenir un catalogue de modèles versionnés, avec des alias (`champion`). Il faut pour ça enregistrer le modèle comme un " modèle MLflow " (`mlflow.onnx.log_model`) et non comme un simple fichier (`log_artifact`). À explorer si le temps le permet.
