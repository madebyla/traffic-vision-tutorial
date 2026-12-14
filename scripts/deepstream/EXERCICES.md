# #7 : DeepStream, détecteur, suivi et classifieur

Objectif : faire tourner un pipeline vidéo sur les extraits du #1. Le détecteur de NVIDIA trouve les véhicules, le suivi leur donne un identifiant, et **ton classifieur** (le `champion` du #6) affiche leur type sur la vidéo.

```
vidéo MP4 -> décodage GPU -> nvstreammux -> détecteur (nvinfer) -> suivi (nvtracker) -> ton classifieur (nvinfer) -> dessin (nvdsosd) -> encodage NVENC -> MP4
```

| Fichier | Rôle |
|---|---|
| [src/trafic/export.py](../../src/trafic/export.py) | `add_softmax` (exercice 1) |
| [tests/test_export.py](../../tests/test_export.py) | `test_add_softmax` (fourni) |
| [prepare_onnx.py](prepare_onnx.py) | télécharge le `champion` depuis MLflow, ajoute la softmax (exercice 1) |
| [configs/deepstream/app.txt](../../configs/deepstream/app.txt) | le pipeline `deepstream-app` (exercices 2 et 3) |
| [configs/deepstream/sgie_vehicles.txt](../../configs/deepstream/sgie_vehicles.txt) | la config `nvinfer` de ton classifieur (exercices 3 et 4) |
| [configs/deepstream/labels_vehicles.txt](../../configs/deepstream/labels_vehicles.txt) | les noms de tes classes (exercice 3) |

### Deux conteneurs, deux terminaux

| Quoi | Où | Prompt |
|---|---|---|
| Python, `pytest`, `prepare_onnx.py` | Dev Container (conteneur `train`) | `dev@...:/workspace$` |
| `deepstream-app`, `gst-launch-1.0` | conteneur `deepstream`, depuis le **terminal SSH** du serveur | `docker compose exec deepstream ...`, ou un shell : `docker compose exec deepstream bash` (prompt `root@...:/workspace#`) |

Les deux voient les mêmes dossiers : `/workspace` (le dépôt) et `/work` (les données). Le conteneur `deepstream` démarre avec `docker compose --profile deepstream up -d deepstream` (le profil est obligatoire : ce service ne démarre pas avec un simple `up`). `exit` (ou `Ctrl+D`) quitte le shell du conteneur sans l'arrêter : il tourne `sleep infinity`.

**Créer les dossiers de `/work` depuis le Dev Container**, jamais depuis `deepstream` : ce conteneur tourne en `root`, et un dossier créé par root ne se modifie plus depuis le Dev Container (`Permission denied`).

Vérifier l'environnement avant de commencer (terminal SSH) :

```bash
docker compose exec deepstream bash -c "nvidia-smi -L && ls /work/clips | head -3 && deepstream-app --version"
```

Attendu : 2 GPU, des extraits `.mp4` du #1, `deepstream-app version 8.0.0`.

### Pannes possibles

| Symptôme | Cause | Remède |
|---|---|---|
| des dizaines de `GStreamer-WARNING ... Failed to load plugin` | GStreamer inventorie ses plugins ; ceux-là (DVD, MP3...) n'ont pas leurs bibliothèques dans l'image | rien : on ne s'en sert pas, et l'inventaire est mis en cache au premier lancement |
| le 1er lancement reste bloqué 1 à 3 minutes après `Trying to create engine from model files` | TensorRT construit le moteur (optimisation du modèle pour ce GPU) | attendre ; c'est l'objet de l'exercice 4 |
| `Failed to initialize NVML`, `No supported gpu backend found!`, ou `cudaErrorNoDevice` suivi de `Failed to parse group property` et `Could not open device '/dev/v4l2-nvenc'` | un conteneur a perdu les GPU (fréquent pour un conteneur démarré depuis longtemps) | sur le serveur : `docker compose up -d --force-recreate train`, ou `docker compose --profile deepstream up -d --force-recreate deepstream` ; puis *Reload Window* pour le Dev Container. Des résultats incohérents d'un coup (étiquettes absurdes) : recréer le conteneur avant de chercher plus loin |
| `Permission denied` en créant ou supprimant dans `/work/deepstream` | le dossier ou le fichier a été créé par le conteneur `deepstream` (root) | depuis le terminal SSH : `docker compose exec deepstream chown -R $(id -u):$(id -g) /work/deepstream` (`$(id -u)` est calculé sur le serveur) |
| une erreur Python qui ne correspond pas à la ligne affichée | le fichier a été enregistré pendant que le script tournait : Python exécute la version lue au lancement, mais affiche la ligne du fichier actuel | relancer |
| `** WARN: ... Unknown key '...'` au début du log | une clé mal écrite dans la config : elle est ignorée, la valeur par défaut s'applique | lire les `WARN` du début de chaque lancement |
| `No such file or directory` sur `/work/...` | commande lancée sur le serveur ou sur le PC, pas dans un conteneur | sur le serveur, `/work` s'appelle `~/trafic_work` ; regarder le prompt |
| `Failed to parse group property` ou `Failed to parse config file` | une valeur `...` pas encore remplacée, ou une faute de frappe | le message cite la ligne |

---

## 0. GStreamer et DeepStream (découverte, sans code)

### Le principe

**GStreamer** construit des traitements vidéo comme une chaîne d'**éléments** reliés par des **pads** (les prises d'entrée et de sortie). Chaque élément fait une chose : lire un fichier, démultiplexer, décoder, encoder, écrire. Deux éléments ne se relient que s'ils s'accordent sur le format des données échangées : les **caps** (*capabilities* : type, taille, format des pixels, mémoire CPU ou GPU).

**DeepStream** ajoute des éléments NVIDIA qui gardent les images sur le GPU (`memory:NVMM`) du décodage à l'encodage :

| Élément | Rôle |
|---|---|
| `nvv4l2decoder` | décode la vidéo sur le GPU (NVDEC, #1) |
| `nvstreammux` | regroupe les images d'une ou plusieurs sources en **lots** (*batch*), à une taille commune |
| `nvinfer` | lance un modèle TensorRT : un **détecteur** sur l'image entière (primaire, PGIE) ou un **classifieur** sur chaque objet détecté (secondaire, SGIE) |
| `nvtracker` | le suivi : relie les détections d'une image à la suivante et leur donne un identifiant |
| `nvdsosd` | dessine les boîtes et les textes (*On-Screen Display*) |
| `nvv4l2h264enc` | encode en H.264 sur le GPU (NVENC, #1) |

Les résultats (boîtes, classes, identifiants) ne sont pas dans l'image : ils voyagent **à côté**, dans des **métadonnées** attachées à chaque lot. `nvdsosd` les lit pour dessiner.

### Exemples à essayer

D'abord, dans le **Dev Container** (pour que le dossier t'appartienne, voir plus haut) :

```bash
mkdir -p /work/deepstream
```

Puis dans le conteneur `deepstream` (`docker compose exec deepstream bash`, depuis le terminal SSH).

`gst-launch-1.0` est l'outil en ligne de commande de GStreamer : il construit le pipeline décrit après lui et le lance (le `1.0` est la version de l'API). C'est l'équivalent de `ffmpeg` au #1, sauf qu'on écrit soi-même chaque étape.

a) Un pipeline jouet : une mire de test, 60 images, jetées à la fin.

```bash
gst-launch-1.0 -v videotestsrc num-buffers=60 ! "video/x-raw,width=320,height=240,framerate=30/1" ! videoconvert ! fakesink
```

| Morceau | Rôle |
|---|---|
| `-v` | affiche les caps négociées entre chaque paire d'éléments |
| `videotestsrc` | un élément **source** : fabrique une mire de test, sans fichier |
| `num-buffers=60` | une **propriété** de l'élément (`nom=valeur`) : s'arrêter après 60 images |
| `!` | relie la sortie de l'élément de gauche à l'entrée de celui de droite |
| `"video/x-raw,width=320,..."` | un **filtre de caps** : impose le format entre deux éléments |
| `videoconvert` | convertit le format des pixels si l'élément suivant en demande un autre |
| `fakesink` | un élément **puits** : reçoit les images et les jette |

Cherche dans la sortie les lignes `caps = video/x-raw, ...`. Les propriétés et les formats acceptés d'un élément : `gst-inspect-1.0 videotestsrc` ; tous les éléments DeepStream : `gst-inspect-1.0 | grep nv`.

b) Décoder un extrait du #1 sur le GPU :

```bash
gst-launch-1.0 filesrc location=/work/clips/cb86b1d9-7735472c.mp4 ! qtdemux ! h264parse ! nvv4l2decoder ! fakesink
```

`qtdemux` sépare les pistes du MP4 ; `h264parse` découpe le flux H.264 en images ; `nvv4l2decoder` les décode. Attendu : `Got EOS from element "pipeline0"` (*End Of Stream* : fin de la vidéo).

c) Le pipeline complet du détecteur, écrit à la main (une seule ligne) : c'est ce que `deepstream-app` construira pour toi à l'exercice 2.

```bash
gst-launch-1.0 filesrc location=/work/clips/cb86b1d9-7735472c.mp4 ! qtdemux ! h264parse ! nvv4l2decoder ! m.sink_0 nvstreammux name=m batch-size=1 width=1280 height=720 ! nvinfer config-file-path=/opt/nvidia/deepstream/deepstream/samples/configs/deepstream-app/config_infer_primary.txt batch-size=1 ! nvvideoconvert ! "video/x-raw(memory:NVMM),format=RGBA" ! nvdsosd ! nvvideoconvert ! "video/x-raw(memory:NVMM),format=NV12" ! nvv4l2h264enc ! h264parse ! qtmux ! filesink location=/work/deepstream/gst_detecteur.mp4
```

Le premier lancement est long : TensorRT construit le moteur du détecteur (voir l'exercice 4). `m.sink_0` relie le décodeur à la première entrée de `nvstreammux` (nommé `m`) : un mux a une entrée par source. Les deux `nvvideoconvert` changent le format des pixels : `nvdsosd` dessine en RGBA, l'encodeur attend du NV12.

Le pipeline c, avec les caps entre les éléments (en vert : DeepStream, sur le GPU ; en gris : GStreamer standard) :

```mermaid
flowchart TD
    A[filesrc<br/><i>lit le fichier MP4</i>] -->|"video/quicktime"| B[qtdemux<br/><i>sépare les pistes</i>]
    B -->|"video/x-h264 (compressé)"| C[h264parse<br/><i>découpe en images</i>]
    C -->|"video/x-h264, byte-stream"| D[nvv4l2decoder<br/><i>décode, NVDEC</i>]
    D -->|"video/x-raw(memory:NVMM), NV12, 1280x720"| E[nvstreammux<br/><i>lots + métadonnées</i>]
    E -->|"NVMM, NV12, batch-size=1 + métadonnées"| F[nvinfer, PGIE<br/><i>détecteur : boîtes + classes</i>]
    F -->|"mêmes caps, métadonnées remplies"| G[nvvideoconvert<br/><i>NV12 -> RGBA</i>]
    G -->|"filtre : NVMM, format=RGBA"| H[nvdsosd<br/><i>dessine boîtes et textes</i>]
    H -->|"NVMM, RGBA, boîtes dans les pixels"| I[nvvideoconvert<br/><i>RGBA -> NV12</i>]
    I -->|"filtre : NVMM, format=NV12"| J[nvv4l2h264enc<br/><i>encode, NVENC</i>]
    J -->|"video/x-h264, byte-stream"| K[h264parse<br/><i>remet au format MP4</i>]
    K -->|"video/x-h264, stream-format=avc"| L[qtmux<br/><i>range dans un MP4</i>]
    L -->|"video/quicktime"| M[filesink<br/><i>écrit le fichier</i>]

    classDef ds fill:#E1F5EE,stroke:#0F6E56,color:#085041
    classDef gst fill:#F1EFE8,stroke:#5F5E5A,color:#444441
    class D,E,F,G,H,I,J ds
    class A,B,C,K,L,M gst
```

Pour voir toutes les caps réellement négociées : relance avec `-v` et `2>&1 | grep "caps ="`.

**Détecteur ou classifieur ?** La commande ne le dit pas : c'est la config de `nvinfer` (`config-file-path`). Ce fichier, et le modèle du détecteur, sont fournis par NVIDIA dans l'image : `/opt/nvidia/deepstream/deepstream/samples/` (`configs/deepstream-app/`, `models/Primary_Detector/`). Regarde ce qui en fait un détecteur primaire :

```bash
grep -E "process-mode|network-type|gie-unique-id|onnx-file|labelfile" /opt/nvidia/deepstream/deepstream/samples/configs/deepstream-app/config_infer_primary.txt
```

Un détecteur donne la boîte **et** sa classe en un seul passage (d'où `road_sign` sur la vidéo) ; un classifieur secondaire serait un **2e** `nvinfer` plus loin dans le pipeline. Il n'y en a pas encore ici.

Pour voir la vidéo : dans VS Code (Dev Container), dossier `/work/deepstream` (*File -> Add Folder to Workspace...* si besoin), clic droit sur le fichier -> *Download*.

**Questions :**
- (+) À quoi servent les caps ? Que se passerait-il sans le filtre `format=RGBA` devant `nvdsosd` ? (Essaie de l'enlever. Si rien ne change, cherche pourquoi : `gst-inspect-1.0 nvdsosd`, section *Pad Templates*, et le format négocié avec `-v ... 2>&1 | grep "nvdsosd0.*sink: caps"`.)
- Pourquoi les boîtes ne sont-elles pas dessinées par `nvinfer` lui-même, mais par un autre élément ?

---

## 1. Le classifieur pour DeepStream

### Le principe

Deux préparations avant DeepStream :

1. **Récupérer le bon modèle** : celui qui porte l'alias `champion` dans le Model Registry (#6, bonus). On ne recopie pas un chemin de run à la main : on demande " le champion ", et déplacer l'alias suffit pour changer de modèle.
2. **Sortir des probabilités** : ton ONNX sort des **logits** (des scores quelconques, éventuellement négatifs). Le classifieur de DeepStream (`nvinfer` en mode classifieur) prend la plus grande valeur de la sortie et la compare à `classifier-threshold`, une probabilité entre 0 et 1. Il n'applique pas de softmax lui-même. On ajoute donc une couche `Softmax` à la fin du graphe ONNX, sans repasser par PyTorch.

Si tu n'as pas fait le bonus Model Registry du #6, remplace `download_champion` par le chemin d'un ONNX du #6 : `/work/models/mlflow/<run_id>/vehicle_classifier.onnx`.

### Un graphe ONNX à la main : exemple jouet

Un fichier ONNX contient un **graphe** : des entrées, des sorties, et une liste de **nœuds** (une opération chacun, qui lit et écrit des tenseurs **par leur nom**). Le module `onnx.helper` les fabrique. À coller dans `python` (Dev Container) :

```python
import numpy as np
import onnx
import onnxruntime as ort
from onnx import TensorProto, helper

# Un graphe d'un seul nœud : y = Relu(x), avec un lot de taille libre ("n")
x = helper.make_tensor_value_info("x", TensorProto.FLOAT, ["n", 3])
y = helper.make_tensor_value_info("y", TensorProto.FLOAT, ["n", 3])
relu = helper.make_node("Relu", inputs=["x"], outputs=["y"])
model = helper.make_model(helper.make_graph([relu], "jouet", [x], [y]), opset_imports=[helper.make_opsetid("", 17)])
onnx.checker.check_model(model)
onnx.save(model, "/tmp/jouet.onnx")

# Ajouter un nœud à la fin : z = Neg(y), et faire de z la nouvelle sortie
graph = model.graph
graph.node.append(helper.make_node("Neg", inputs=["y"], outputs=["z"]))
del graph.output[:]                                                          # vide la liste des sorties déclarées
graph.output.append(helper.make_tensor_value_info("z", TensorProto.FLOAT, ["n", 3]))
onnx.checker.check_model(model)
onnx.save(model, "/tmp/jouet2.onnx")

for path in ["/tmp/jouet.onnx", "/tmp/jouet2.onnx"]:
    session = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
    print(path, session.get_outputs()[0].name, session.run(None, {"x": np.array([[-1.0, 0.0, 2.0]], dtype=np.float32)})[0])
```

Attendu : `y [[0. 0. 2.]]`, puis `z [[-0. -0. -2.]]`. `y` existe toujours dans le 2e graphe, mais ce n'est plus une sortie : c'est un résultat intermédiaire.

### À faire

a) Complète `add_softmax` dans [src/trafic/export.py](../../src/trafic/export.py). Le test est fourni :

```bash
pytest -v tests/test_export.py
```

Résultat attendu : `test_add_softmax PASSED`.

b) Complète `download_champion` dans [prepare_onnx.py](prepare_onnx.py), puis :

```bash
python scripts/deepstream/prepare_onnx.py
```

Résultat attendu : la version et le run du champion, `Écrit : /work/models/deepstream/vehicle_classifier.onnx`, une sortie de forme `(4, 5)` et des sommes à `1.`.

Pour voir ce que contient un " modèle MLflow " téléchargé (dans `python`) :

```python
import mlflow, os
d = mlflow.artifacts.download_artifacts(artifact_uri="models:/vehicle_classifier@champion", dst_path="/tmp/champion")
print(type(d), d, os.listdir(d))
```

**Questions :**
- (+) Pourquoi DeepStream a-t-il besoin de probabilités et pas de logits ? Que se passerait-il avec `classifier-threshold=0.5` sur des logits ?
- La softmax change-t-elle la classe prédite ? (Regarde la dernière ligne du test.)

---

## 2. `deepstream-app` : détecteur, suivi, vidéo annotée

### Le principe

Écrire le pipeline à la main (exemple c) devient vite illisible. `deepstream-app` est un programme fourni par NVIDIA qui le construit à partir d'un fichier de configuration à sections : `[source0]` (la vidéo), `[streammux]`, `[primary-gie]` (le détecteur), `[tracker]`, `[secondary-gie0]` (un classifieur), `[osd]`, `[sink0]` (la sortie). GIE = *GPU Inference Engine*, l'ancien nom de `nvinfer`. Une section a `enable=1` ou `0` : on allume les morceaux un par un.

Le détecteur est fourni par NVIDIA : TrafficCamNet, avec 4 classes, `0=car 1=bicycle 2=person 3=road_sign`. Il ne distingue pas voiture, camion et bus : pour lui, c'est un `car`. C'est ton classifieur qui précisera.

### À faire

a) Le détecteur seul. Complète les `TODO (exercice 2)` de [configs/deepstream/app.txt](../../configs/deepstream/app.txt) (`[source0]`, `[streammux]`, `[sink0]`), puis, dans le terminal SSH :

```bash
docker compose exec deepstream deepstream-app -c /workspace/configs/deepstream/app.txt
```

Résultat attendu : `App run successful`, et ta vidéo dans `/work/deepstream/`, avec des boîtes de couleur (une couleur par classe du détecteur : `bbox-border-color<n>` dans `[primary-gie]`). Le moteur du détecteur construit dans l'exemple c est réutilisé : pas d'attente.

Pas de ligne `**PERF:` ? Un extrait de 15 s est traité plus vite que l'intervalle de mesure. Pour mesurer les FPS : `perf-measurement-interval-sec=1` (des secondes **entières** : `0.1` n'affiche rien), `[tests]` `file-loop=1` pour rejouer la vidéo en boucle, `[sink0]` `type=1` (fakesink : sans l'encodage, qui fausserait la comparaison), puis `Ctrl+C` après quelques lignes. Note la moyenne, entre parenthèses. Remets ensuite `type=3` et `file-loop=0`.

b) Le suivi. Dans `[tracker]`, `enable=1`, puis relance avec un autre nom de sortie (`output-file`). Chaque boîte porte maintenant un numéro.

Le tracker est **NvDCF** (NVIDIA) : un filtre d'apparence par objet, un filtre de Kalman pour le mouvement, puis une association entre détections et pistes. Pour en essayer un autre, seul `ll-config-file` change (la bibliothèque est la même) ; la liste : `ls /opt/nvidia/deepstream/deepstream/samples/configs/deepstream-app/ | grep tracker`. `config_tracker_IOU.yml` est le plus simple, `config_tracker_NvSORT.yml` marche tel quel ; `NvDCF_accuracy` demande un modèle de ré-identification absent de l'image (`ReID` dans le `.yml`).

**Questions :**
- (+) À quoi sert le suivi ? Un identifiant qui change pour un même véhicule : qu'est-ce que ça fausserait au comptage des véhicules (bonus) ?
- Pourquoi `width` et `height` de `[streammux]` doivent-elles être celles de la vidéo ? (Indice : `enable-padding=0`.)
- Les FPS de `**PERF:` : combien d'images par seconde, comparé aux 30 i/s de la vidéo ? Peut-on traiter plusieurs flux en temps réel ? (Comparer des mesures faites dans les mêmes conditions : même `[sink0]` `type`.)

---

## 3. Ton classifieur en classifieur secondaire

### Le principe

Le classifieur secondaire reçoit chaque boîte du détecteur, **découpe** le véhicule dans l'image, le redimensionne à 224 x 224, le prépare, puis le classe. Sa classe s'affiche après celle du détecteur (`car 12 truck` : détecteur, identifiant, ton classifieur).

**Le point le plus important du chapitre** : la préparation doit être **exactement** celle de l'entraînement (`build_transforms(train=False)` dans [src/trafic/data.py](../../src/trafic/data.py)). Une différence (ordre des couleurs, normalisation faite deux fois, image non étirée) ne plante pas : elle donne de mauvaises classes, sans aucun message. `nvinfer` prépare chaque pixel ainsi :

```
entrée du modèle = net-scale-factor x (pixel - offsets)        (pixel entre 0 et 255)
```

Rappel du #5 : ton ONNX contient déjà la normalisation ImageNet (`NormalizedModel`) et attend des valeurs entre 0 et 1, en RGB.

Où est branché ton modèle : `app.txt` `[secondary-gie0]` -> `config-file=.../sgie_vehicles.txt` -> `onnx-file=/work/models/deepstream/vehicle_classifier.onnx`, écrit par `prepare_onnx.py` (exercice 1) depuis le champion MLflow.

Le fichier des classes d'un classifieur a un format particulier : **une seule ligne**, les classes séparées par `;`, dans l'ordre des sorties du modèle. (Une ligne par sortie du modèle, pour un modèle à plusieurs sorties ; un détecteur, lui, a une classe par ligne.)

### À faire

a) Écris [configs/deepstream/labels_vehicles.txt](../../configs/deepstream/labels_vehicles.txt) (l'ordre est affiché par `prepare_onnx.py`).

b) Complète les `TODO (exercice 3)` de [configs/deepstream/sgie_vehicles.txt](../../configs/deepstream/sgie_vehicles.txt). Avant d'écrire, remplis ce tableau :

| À l'entraînement (`data.py`, `export.py`) | Paramètre `nvinfer` | Valeur |
|---|---|---|
| `T.Resize((IMG_SIZE, IMG_SIZE))` | `maintain-aspect-ratio` | |
| `ToTensor()` : pixels 0...255 -> 0...1 | `net-scale-factor` | |
| images ouvertes avec `.convert("RGB")` | `model-color-format` | |
| `Normalize(MEAN, STD)` | `offsets` | |
| boîtes d'au moins `MIN_SIZE` pixels (#2) | `input-object-min-width`, `input-object-min-height` | |

c) Dans `app.txt`, `[secondary-gie0]` : `enable=1`. Relance avec un nouveau nom de sortie. Le premier lancement construit le moteur de ton classifieur (1 à 2 minutes).

Résultat attendu : `App run successful`, et sur la vidéo, une 2e étiquette (`car`, `truck`, `bus`, `motor`, `bike`) sur les véhicules assez grands. Les boîtes `person` et `road_sign` restent dessinées par le détecteur, sans 2e étiquette.

**Si les étiquettes manquent ou sont fausses**, couper le problème en deux :
1. `classifier-threshold=0` : des étiquettes apparaissent-elles ? (Le seuil s'applique après le modèle : pas de moteur à reconstruire.) Un classifieur juste dépasse 0,5 sur la plupart des véhicules bien visibles ; sinon, c'est suspect.
2. Le même ONNX **hors DeepStream** (`run_onnx`), sur des découpes de val préparées comme DeepStream (RGB, étirées à 224 x 224, `/ 255`) : si le modèle a raison ici, le problème est dans DeepStream ; sinon, dans le modèle. Changer une seule chose à la fois (marge des découpes, filtre de redimensionnement, `/ 255`...).
3. Avant de chercher plus loin, recréer le conteneur `deepstream` (voir *Pannes possibles*).

**Questions :**
- (+) Pour chaque ligne du tableau, que se passerait-il avec la mauvaise valeur ? Laquelle de ces erreurs serait visible tout de suite, laquelle passerait inaperçue ?
- Pourquoi classer les boîtes `car` **et** `bicycle` du détecteur, et pas les `person` ?
- Les véhicules lointains n'ont pas d'étiquette de ton classifieur : pourquoi ? Est-ce un défaut ?

---

## 4. Le moteur TensorRT en cache, et des vidéos jamais vues

### Le principe

`nvinfer` ne lance pas l'ONNX tel quel : TensorRT le **compile** d'abord en un **moteur** (*engine*), optimisé pour ce GPU, cette précision (`network-mode`) et cette taille de lot (`batch-size`). La compilation prend une à quelques minutes, et le moteur est écrit à côté de l'ONNX (`...onnx_b16_gpu0_fp16.engine`). Si la config donne son chemin (`model-engine-file`) et qu'il existe, `nvinfer` le charge directement.

Un moteur ne vaut que pour une combinaison : un autre GPU, une autre version de TensorRT, un autre `batch-size` ou une autre précision demandent un nouveau moteur. Un nouveau champion aussi : c'est un autre ONNX.

### À faire

a) Retrouve dans le log de l'exercice 3 la ligne `serialize cuda engine to file: ...`, puis renseigne `model-engine-file` dans `sgie_vehicles.txt`. Mesure le temps total, avant et après :

```bash
time docker compose exec deepstream deepstream-app -c /workspace/configs/deepstream/app.txt
```

Avec le cache, le log dit `deserialized trt engine from :...` au lieu de `Trying to create engine from model files`. Seule la ligne `real` de `time` compte : `user` et `sys` mesurent le client `docker compose`, qui ne fait qu'attendre.

Pour mesurer **sans** le cache, fais disparaître le moteur : `nvinfer` ne trouve plus le fichier de `model-engine-file`, le reconstruit depuis l'ONNX et l'écrit sous le même nom. Le moteur appartient à root (il a été écrit par le conteneur `deepstream`) : renomme-le depuis ce conteneur, pas depuis le Dev Container.

```bash
docker compose exec deepstream mv /work/models/deepstream/vehicle_classifier.onnx_b16_gpu0_fp16.engine /work/models/deepstream/ancien.engine
```

Puis relance avec `time`.

b) Lance le pipeline sur **3 autres extraits** (`uri` dans `[source0]`, et un `output-file` par extrait). Regarde les vidéos : où le classifieur se trompe-t-il, où hésite-t-il ?

| Mesure | Valeur |
|---|---|
| Temps total, 1er lancement (construction du moteur) | |
| Temps total, avec le moteur en cache | |
| FPS, détecteur seul | |
| FPS, détecteur + suivi | |
| FPS, détecteur + suivi + classifieur | |

Les FPS : moyenne de `**PERF:` (entre parenthèses), en boucle, avec `fakesink` (voir l'exercice 2), en ne changeant qu'une section à la fois.

Observations sur les 3 extraits (2 ou 3 lignes) : erreurs fréquentes, étiquettes qui changent d'une image à l'autre, objets non classés.

**Questions :**
- (+) Pourquoi ne pas livrer directement le moteur `.engine` plutôt que l'ONNX ? Quand faut-il le reconstruire ?
- Une étiquette qui change d'une image à l'autre pour un même identifiant : pourquoi ? Quelle information de DeepStream permettrait de la stabiliser ? (Indice : `classifier-async-mode`.)

---

## Bonus

- **Comptage des véhicules uniques par type** : `[application]` -> `kitti-track-output-dir=/work/deepstream/kitti` écrit les objets suivis, un fichier par image, au format KITTI (un format texte standard d'annotation : une ligne par objet, la classe, puis l'identifiant de suivi et la boîte). Le dossier se crée depuis le Dev Container ; garder le suivi allumé et `file-loop=0`. Un script `pandas` compte les identifiants uniques par classe. À vérifier d'abord : la classe de ton classifieur y figure-t-elle, ou seulement celle du détecteur ? Et combien d'images dure chaque identifiant (un identifiant très court est suspect) ?
- **Multi-flux** : dans une copie de la config (`app_4flux.txt`), une section par vidéo (`[source0]` à `[source3]`, `type=2`), `batch-size=4` dans `[streammux]` et `[primary-gie]` (avec `model-engine-file` en commentaire : un moteur `b4` sera construit), `[tiled-display]` `enable=1` en 2 x 2. Les FPS par flux et au total, avec 1 puis 4 flux. Pièges : en mosaïque, `deepstream-app` ne dessine que les boîtes, sans les textes ; des cases noires au début viennent de lots incomplets (`batched-push-timeout`, dans `[streammux]`).
- **FP16 contre FP32** : `network-mode=0` dans `sgie_vehicles.txt` (un autre moteur). Les étiquettes changent-elles ?
- **Le filtre de redimensionnement** : à l'entraînement, `T.Resize` interpole en bilinéaire ; `nvinfer` utilise par défaut un filtre plus simple (`scaling-filter=0`). Essaie `scaling-filter=1` (bilinéaire) dans `sgie_vehicles.txt` : les étiquettes changent-elles ?
- **`classifier-async-mode=1`** : le classifieur tourne en tâche de fond et réutilise la classe d'un objet suivi. Effet sur les FPS et sur la stabilité des étiquettes ?
