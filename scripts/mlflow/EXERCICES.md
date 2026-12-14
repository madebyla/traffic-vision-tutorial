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

### Pannes possibles

| Symptôme | Cause | Remède |
|---|---|---|
| `Failed to initialize NVML`, `Appareil : cpu`, `No supported gpu backend found!` | le conteneur a perdu les GPU | dans un terminal SSH sur le serveur, `docker compose up -d --force-recreate train`, puis *Reload Window* dans VS Code ; vérifier avec `nvidia-smi -L` (2 GPU). Ne pas exporter `CUDA_VISIBLE_DEVICES` |
| `Could not resolve host: mlflow` | la commande est lancée sur le serveur (prompt `...@serveur:~$`), pas dans le conteneur | le nom `mlflow` n'existe que dans le réseau Docker Compose : lancer depuis le terminal du Dev Container (prompt `dev@...:/workspace$`) |
| `curl: command not found` dans le conteneur | `curl` n'est pas installé dans l'image | tester avec Python (voir section 1) |

---

## 1. MLflow et `MLFlowLogger`

### Le principe

MLflow range les entraînements dans une base, consultable dans une interface web :

| Mot | Ce que c'est | Ici |
|---|---|---|
| **expérience** | un dossier qui regroupe des runs comparables | `vehicle_classifier` |
| **run** | un entraînement | `reference`, `ponderation` |
| **paramètre** | un réglage : **une seule valeur** par run | `lr`, `pretrained`, `class_weights` |
| **métrique** | un résultat, qui évolue : **une valeur par époque**, donc une courbe | `val_loss`, `val_balanced_acc`, `val_recall_motor`... |
| **artefact** | un fichier attaché au run | `config.yaml`, le modèle ONNX |

Le serveur MLflow tourne dans le conteneur `mlflow`. Son adresse dépend de **qui pose la question** :

| Depuis | Adresse |
|---|---|
| le conteneur `train` (ton code, le Dev Container) | `http://mlflow:5000` (déjà dans la variable `MLFLOW_TRACKING_URI`) |
| le serveur (terminal SSH) | `http://localhost:<MLFLOW_PORT>` (le port est dans `.env`) |
| le PC (navigateur) | le lien du port 5000 dans l'onglet *Ports* de VS Code |

Vérifier que le conteneur `train` joint le serveur (pas de `curl` dans le conteneur, le client MLflow suffit) :

```bash
python -c "import mlflow; print(mlflow.get_tracking_uri()); print(mlflow.search_experiments())"
```

Résultat attendu : `http://mlflow:5000`, puis une liste avec au moins l'expérience `Default`.

### Un exemple jouet

À coller dans `python` (la ligne vide après le bloc `with` est obligatoire). Il **n'entraîne rien** : il envoie des valeurs inventées (`1 / (step + 1)` imite une perte qui baisse), pour voir les trois sortes de données sans attendre un entraînement. MLflow ne fait que ranger ce qu'on lui envoie.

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

Si rien n'apparaît :
- la page ne se rafraîchit pas seule : `F5` ;
- la colonne de gauche *Experiments* affiche `Default` par défaut : cliquer sur `essais` ;
- le lien `http://mlflow:5000/#/...` affiché par Python ne marche pas sur le PC (même raison que ci-dessus) : garder l'adresse de l'onglet et remplacer seulement la fin par `#/experiments/<numéro>`.

Lightning fait la même chose avec `MLFlowLogger` : `self.log(...)` devient `log_metric`, `save_hyperparameters()` devient `log_param`. Tu n'écriras aucun `log_metric` toi-même. Ensuite, supprime `essais` dans l'interface (case à cocher -> *Delete*).

### À faire

a) Complète [configs/mlflow.yaml](../../configs/mlflow.yaml), puis vérifie que le logger a bien changé, sans rien lancer :

```bash
python scripts/lightning/cli.py fit --config configs/base.yaml --config configs/mlflow.yaml --print_config | grep -A 12 "logger:"
```

Résultat attendu : `class_path: lightning.pytorch.loggers.MLFlowLogger`, avec ton `experiment_name` et ton `tracking_uri`. Une ligne `save_dir: /work/models/cli` reste affichée : LightningCLI garde les `init_args` de `base.yaml` dont le nom existe aussi dans la nouvelle classe. C'est sans effet, `MLFlowLogger` l'ignore quand `tracking_uri` est donné.

b) Un essai rapide, en empilant trois YAML, avec un nom de run :

```bash
python scripts/lightning/cli.py fit --config configs/base.yaml --config configs/mlflow.yaml --config configs/essai_rapide.yaml --trainer.logger.init_args.run_name essai
```

À la fin, le message `log_onnx : pas encore écrit` est normal (exercice 2). Dans l'interface : expérience `vehicle_classifier` -> run `essai`. Tu dois y trouver les paramètres (`lr`, `pretrained`, `class_weights`), les métriques (`train_loss`, `val_*`) et l'artefact `config.yaml`.

Ce que le logger change, et ce qu'il ne change pas : les paramètres, les métriques et `config.yaml` partent dans le run ; `best.ckpt` reste dans `/work/models/cli/` (c'est `ModelCheckpoint` qui l'écrit, pas le logger) ; les anciens `metrics.csv` des #4 et #5 restent où ils sont.

**Questions :**
- (+) Où retrouves-tu, dans le run, chaque élément du tableau " Le principe " (quel onglet) ? Qu'est-ce qui est un paramètre, qu'est-ce qui est une métrique, et quel critère les distingue ?
- Pourquoi `http://mlflow:5000` dans le YAML, alors que dans le navigateur du PC c'est `localhost` ? (Indice : qui pose la question, depuis quelle machine, et qui traduit le nom `mlflow` ?)
- Où sont vraiment stockés les runs ? Que deviennent-ils après un `docker compose down` ? (Indice : la commande du service `mlflow` et ses volumes, dans [docker-compose.yml](../../docker-compose.yml) : il y a deux stockages.)

---

## 2. Le modèle ONNX dans le run

### Le principe

Un run doit permettre de retrouver **le modèle qu'il a produit**. Or `base.yaml` écrit toujours le même `/work/models/cli/best.ckpt` : le run suivant l'écrase. On exporte donc le meilleur checkpoint en ONNX **juste après `fit`, dans le même processus**, et on l'envoie au run. C'est ce que fait `log_onnx`, appelée par `cli.py` après chaque `fit`.

`log_onnx` relie deux objets du `trainer` qui ne se connaissent pas :

| Objet | Ce que c'est | Ce qu'il donne |
|---|---|---|
| `trainer.checkpoint_callback` | le `ModelCheckpoint` de `base.yaml` | **où** est le meilleur modèle (`.best_model_path`) et **son score** (`.best_model_score`) |
| `trainer.logger` | le `MLFlowLogger` de `mlflow.yaml` | **le run** : `.run_id` et `.experiment` (un `MlflowClient`, pour lui envoyer des choses) |

Le run garde aussi `best_val_balanced_acc`, le score du checkpoint exporté. Ce n'est pas la même chose que `val_balanced_acc` : les métriques que MLflow affiche sont celles de la **dernière** époque, pas de la meilleure.

### Le client MLflow : un exemple jouet

Dans l'exemple de la section 1, `mlflow.log_text(...)` savait tout seul de quel run il s'agissait (le `with start_run`). Ici, le run a été créé par Lightning : on passe par le **client**, en lui donnant le numéro du run à chaque appel. À coller dans `python` :

```python
import mlflow
from pathlib import Path

client = mlflow.MlflowClient()
exp = client.get_experiment_by_name("vehicle_classifier")
run = client.create_run(exp.experiment_id, run_name="jouet_client")
run_id = run.info.run_id                       # dans log_onnx : trainer.logger.run_id

Path("/tmp/modele.txt").write_text("un faux modèle")
client.log_artifact(run_id, "/tmp/modele.txt", artifact_path="onnx")   # un FICHIER, dans le dossier onnx/ du run
client.log_metric(run_id, "best_score", 0.5)                           # un NOMBRE
client.set_terminated(run_id)                  # dans log_onnx, inutile : Lightning ferme le run
```

Dans l'interface, run `jouet_client` : `onnx/modele.txt` est dans *Artifacts*, et `best_score` dans *Overview* -> *Metrics* (une métrique n'est jamais dans *Artifacts*). Supprime ensuite ce run.

### À faire

Complète `log_onnx` dans [src/trafic/tracking.py](../../src/trafic/tracking.py), en trois phases : **1. trouver** le checkpoint et son score, **2. convertir** (comme ton `scripts/onnx/export.py` du #5), **3. envoyer** (comme l'exemple jouet). Puis relance l'essai rapide sous un autre nom :

```bash
python scripts/lightning/cli.py fit --config configs/base.yaml --config configs/mlflow.yaml --config configs/essai_rapide.yaml --trainer.logger.init_args.run_name essai_onnx
```

Résultat attendu : plus de message `pas encore écrit` ; dans le run `essai_onnx`, l'artefact `onnx/vehicle_classifier.onnx` (environ 45 Mo) dans *Artifacts*, et la métrique `best_val_balanced_acc` dans *Overview*. Une copie locale :

```bash
ls -lh /work/models/mlflow/*/
```

Le run `essai` (exercice 1) n'a que `val_balanced_acc` ; `essai_onnx` a les deux. Les runs d'essai peuvent ensuite être supprimés dans l'interface (case à cocher -> *Delete*), pour garder une expérience lisible.

**Questions :**
- (+) Pourquoi exporter dans le même processus, juste après `fit`, plutôt qu'avec `scripts/onnx/export.py` une fois tous les runs finis ? (Indice : où est écrit `best.ckpt` ? Que contient-il après deux runs lancés l'un après l'autre ? Comment saurais-tu à quel run appartient un ONNX exporté à la fin ?)
- Pourquoi `log_onnx` ne fait-il rien quand `trainer.is_global_zero` est faux ? (Indice : en DDP, combien de fois le script tourne-t-il, et que vaut le logger sur les autres processus ?)

---

## 3. La pondération des classes

### Le principe

Le train est déséquilibré, même plafonné : `car` et `truck` ont 20 000 images, les classes rares beaucoup moins. Chaque image compte autant dans la perte, donc le modèle apprend surtout les classes nombreuses (au #5 : `val_acc` nettement plus haut que `val_balanced_acc`).

La **perte pondérée** donne un poids à chaque classe : une erreur sur une moto coûte plus cher qu'une erreur sur une voiture. Poids classique : `N / (K x n_classe)`, avec `N` le total d'images, `K` le nombre de classes, `n_classe` le nombre d'images de la classe (1 si toutes les classes ont la même taille ; une classe deux fois plus rare pèse deux fois plus).

Le calcul des poids, sur 3 classes inventées :

```python
comptes = [60, 30, 10]          # une classe fréquente, une moyenne, une rare
N = sum(comptes)                 # 100
K = len(comptes)                 # 3
[N / (K * n) for n in comptes]   # un calcul par élément : une liste ne se divise pas (comptes / K -> TypeError)
```

La perte pondérée :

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

b) Dans [src/trafic/lit.py](../../src/trafic/lit.py), **deux modifications indépendantes** (les deux `TODO (#6, exercice 3)`) :

1. **La perte, dans `__init__`.** Avec `configs/poids_classes.yaml`, LightningCLI crée le modèle avec `LitClassifier(..., class_weights=[...5 poids...])` ; sans ce fichier, `class_weights` vaut `None`. Le paramètre existe déjà, mais personne ne s'en sert : `self.loss_fn` doit devenir la perte pondérée quand des poids sont donnés, la perte habituelle sinon (un `if` / `else`).
2. **`sync_dist=True` sur `val_loss`, dans `validation_step`.** Rien à voir avec la pondération : c'est pour le DDP du #5. Chaque GPU calcule `val_loss` sur sa moitié de la val ; sans `sync_dist`, chacun garde la sienne, et `EarlyStopping` (qui la surveille) peut décider différemment sur les deux GPU. L'oubli est **silencieux** : pas d'erreur, une valeur plausible mais fausse. `val_acc` et `val_balanced_acc` n'en ont pas besoin : ce sont des objets `torchmetrics`, qui additionnent eux-mêmes les compteurs des GPU avant de calculer.

Relance `pytest -v` : `test_fast_dev_run` doit toujours passer (sans pondération).

c) Les poids à recopier :

```bash
python scripts/mlflow/class_weights.py
```

Résultat attendu : `car` et `truck` sous 1, les classes rares au-dessus. Recopie la ligne affichée dans [configs/poids_classes.yaml](../../configs/poids_classes.yaml), puis vérifie :

```bash
python scripts/lightning/cli.py fit --config configs/base.yaml --config configs/mlflow.yaml --config configs/poids_classes.yaml --print_config | grep -A 6 "class_weights"
```

Résultat attendu : tes 5 poids sous `class_weights:`, puis `data:` (la 6e ligne après, le début de la section suivante). `--print_config` n'entraîne rien : il affiche la config finale et s'arrête ; `grep -A 6` garde la ligne trouvée et les 6 suivantes (*after*). Un `1.340` réaffiché `1.34` est normal (lu comme un nombre).

**Questions :**
- (+) Que change la pondération pendant l'entraînement (pense au gradient) ? Qu'est-ce qui ne change pas (les données, les images vues à chaque époque) ? Compare avec le suréchantillonnage (`WeightedRandomSampler`).
- Pourquoi `val_loss` n'est-elle pas comparable entre un run pondéré et un run non pondéré ? (Indice : quelle perte sert en validation ?) Quelles métriques comparer à la place ?

---

## 4. Comparer deux runs

### À faire

Commite et pousse ton travail, puis lance les deux entraînements complets, l'un après l'autre (environ 10 minutes en tout) :

```bash
nohup sh -c "python scripts/lightning/cli.py fit --config configs/base.yaml --config configs/mlflow.yaml --trainer.logger.init_args.run_name reference && python scripts/lightning/cli.py fit --config configs/base.yaml --config configs/mlflow.yaml --config configs/poids_classes.yaml --trainer.logger.init_args.run_name ponderation" > /work/models/mlflow_runs.log 2>&1 &
```

Pas en parallèle : les deux runs écriraient le même `best.ckpt` en même temps. Ces runs tournent sur **1 GPU** (`devices: 1` dans `base.yaml`) : le DDP du #5 était une option de la commande, pas un mode qui reste actif.

Suivre l'avancement (`Ctrl+C` arrête le suivi, pas l'entraînement) :

```bash
tail -f /work/models/mlflow_runs.log
```

### Voir les courbes

| Où | Ce qu'on y voit |
|---|---|
| expérience -> cocher les runs -> vue **Chart** (à côté de *Table*) | une carte par métrique, **une courbe par run** : c'est là qu'on compare |
| run -> *Model metrics* | les courbes d'un seul run |
| cocher les runs -> *Compare* (*Parallel Coordinates*) | seulement la **dernière** valeur de chaque run, pas de courbe |
| tableau des runs -> *Columns* | ajouter une métrique en colonne |

Chaque point d'une courbe est une époque ; l'axe horizontal est parfois le temps, en secondes.

### Le piège de la dernière époque

L'interface affiche la valeur de la **dernière** époque. Or le modèle exporté est la **meilleure** époque (`ModelCheckpoint`), et `EarlyStopping` s'arrête plusieurs époques après le meilleur `val_loss`. Comparer deux runs sur leur dernière époque, c'est comparer des modèles qui ne sont pas ceux que tu as exportés, et un run peut en sortir avantagé à tort.

Vérification rapide : la moyenne des 5 `val_recall_*` affichés doit redonner `best_val_balanced_acc`. Si elle est plus basse, la dernière époque n'est pas la meilleure.

MLflow garde tout l'historique : toutes les métriques de val d'une même époque ont le même `step`. On cherche le `step` du meilleur `val_balanced_acc`, puis on lit les autres métriques à ce `step`. À coller dans `python` :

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

Remplis le tableau avec ces valeurs (celles des modèles exportés) :

| | `reference` | `ponderation` | Écart |
|---|---|---|---|
| Époques jouées (arrêt anticipé ?) | | | |
| `best_val_balanced_acc` | | | |
| `val_acc` | | | |
| `val_recall_car` | | | |
| `val_recall_truck` | | | |
| `val_recall_bus` | | | |
| `val_recall_motor` | | | |
| `val_recall_bike` | | | |

" Époques jouées " = le nombre de points de la courbe, pas l'époque du meilleur checkpoint.

**Conclusion** (3 lignes) : la pondération aide-t-elle `motor` et `bus` ? À quel prix pour `car` et pour `val_acc` ?

**Questions :**
- (+) Quel modèle choisir pour DeepStream (#7), et selon quel critère ? Réponds par usage, chiffres à l'appui : compter les véhicules d'une route (surtout des voitures), ou repérer les motos ? (Attention au mot " généraliser " : les deux modèles sont jugés sur la même val.)
- Un écart de 1 point entre deux runs est-il significatif ? Que faudrait-il faire pour en être sûr ? (Indice : `seed_everything` dans `base.yaml`. Compare l'écart au bruit d'une graine à l'autre, pas au score.)

---

## Bonus

- **`lr` doublé**, sans écrire de nouveau YAML : `--model.lr 0.002 --trainer.logger.init_args.run_name lr_x2`, ajouté à la commande d'un des deux runs. Compare-le au run **de même base** (avec ou sans `poids_classes.yaml`). Mieux, moins bien, ou pareil ? Regarde les courbes `train_loss` et `val_loss` dans la vue *Chart* : des pas trop grands se voient en dents de scie et par un minimum plus haut. Une `val_loss` qui remonte à la fin de **tous** les runs, c'est le surapprentissage (ce que coupe `EarlyStopping`), pas l'effet du `lr`.
- **2 GPU et `lr`** : en DDP, chaque pas voit deux fois plus d'images (lot effectif x2) et il y a deux fois moins de pas par époque. Quel `lr` faudrait-il pour un essai DDP comparable à `reference` ? (Indice : la règle de mise à l'échelle linéaire.) Lancer en DDP : `--trainer.devices 2 --trainer.strategy ddp` ; le log doit contenir `Initializing distributed: GLOBAL_RANK: 0, MEMBER: 1/2`.
- **Les scores du meilleur checkpoint dans le run** : faire écrire par `log_onnx` les `best_val_*` de toutes les métriques du tableau, en relisant l'historique comme le script de la section 4. Pourquoi pas plutôt `trainer.validate(ckpt_path="best")` dans `log_onnx` ? (Indice : en DDP, `validate` doit tourner sur tous les processus.)
- **Model Registry** : MLflow peut tenir un catalogue de modèles versionnés, avec des alias (`champion`). Il faut pour ça enregistrer le modèle comme un " modèle MLflow ", pas comme un simple fichier :

  | | `client.log_artifact` | `mlflow.onnx.log_model` |
  |---|---|---|
  | Ce qu'il reçoit | un chemin | le modèle chargé : `onnx.load(chemin)` |
  | Le run | `run_id` en argument | un run actif : `with mlflow.start_run(run_id=run_id):` (rouvre celui de Lightning) |
  | Ce qu'il enregistre | le fichier seul | le fichier et une fiche `MLmodel` |

  Avec `registered_model_name="vehicle_classifier"`, chaque run crée une nouvelle version (essais compris). Pièges : ne pas reprendre l'`artifact_path` du `log_artifact` (les deux fichiers se mélangeraient dans le même dossier) ; ajouter `import mlflow` et `import onnx` en haut de `tracking.py`. Une version du registre est un **pointeur** vers le dossier du run, pas une copie. Un alias désigne **une seule** version (le poser ailleurs le retire de l'ancienne) : onglet *Models* -> version -> *Aliases*, ou `client.set_registered_model_alias("vehicle_classifier", "champion", version=...)`. Le modèle se charge ensuite par `models:/vehicle_classifier@champion`, sans connaître le run. `current_stage` est l'ancien système (*Staging*, *Production*), à ignorer.
