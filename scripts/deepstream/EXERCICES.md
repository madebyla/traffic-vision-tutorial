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

Les deux voient les mêmes dossiers : `/workspace` (le dépôt) et `/work` (les données). Le conteneur `deepstream` démarre avec `docker compose --profile deepstream up -d deepstream`.

### Pannes possibles

| Symptôme | Cause | Remède |
|---|---|---|
| des dizaines de `GStreamer-WARNING ... Failed to load plugin` | GStreamer inventorie ses plugins ; ceux-là (DVD, MP3...) n'ont pas leurs bibliothèques dans l'image | rien : on ne s'en sert pas, et l'inventaire est mis en cache au premier lancement |
| le 1er lancement reste bloqué 1 à 3 minutes après `Trying to create engine from model files` | TensorRT construit le moteur (optimisation du modèle pour ce GPU) | attendre ; c'est l'objet de l'exercice 4 |
| `Failed to initialize NVML`, `No supported gpu backend found!` | un conteneur a perdu les GPU | sur le serveur : `docker compose up -d --force-recreate train` (ou `deepstream`), puis *Reload Window* pour le Dev Container |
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

Dans le conteneur `deepstream` (`docker compose exec deepstream bash`, depuis le terminal SSH) :

```bash
mkdir -p /work/deepstream
```

a) Un pipeline jouet : une mire de test, 60 images, jetées à la fin. `!` relie deux éléments ; `-v` affiche les caps négociées.

```bash
gst-launch-1.0 -v videotestsrc num-buffers=60 ! "video/x-raw,width=320,height=240,framerate=30/1" ! videoconvert ! fakesink
```

Le texte entre guillemets est un **filtre de caps** : il impose le format entre deux éléments. Cherche dans la sortie les lignes `caps = video/x-raw, ...`.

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

L'image reste sur le GPU (`memory:NVMM`) du décodeur à l'encodeur. `nvinfer` ne modifie pas l'image : il remplit les métadonnées, que `nvdsosd` transforme en pixels. Pour voir toutes les caps : relance avec `-v` et `| grep "caps ="`.

Pour voir la vidéo : dans VS Code (Dev Container), dossier `/work/deepstream` (*File -> Add Folder to Workspace...* si besoin), clic droit sur le fichier -> *Download*.

**Questions :**
- (+) **À quoi servent les caps ? Que se passerait-il sans le filtre `format=RGBA` devant `nvdsosd` ?**

  Les caps (*capabilities*) décrivent le format échangé entre deux éléments : type (`video/x-raw`, `video/x-h264`),
  taille, cadence, format des pixels (NV12, RGBA) et mémoire (`memory:NVMM` = l'image reste sur le GPU).
  Chaque pad annonce les formats qu'il accepte, et GStreamer **négocie** un format commun ; un filtre de caps impose
  ce choix. Sans format commun, le pipeline s'arrête (`not-negotiated`).
  Sans le filtre RGBA, rien ne change dans DeepStream 8 : `gst-inspect-1.0 nvdsosd` montre qu'il accepte RGBA **et**
  NV12, et `-v` confirme que la négociation choisit NV12 (le format du décodeur, passé tel quel). Le filtre rend le
  format explicite au lieu de le laisser à la négociation.

- **Pourquoi les boîtes sont-elles dessinées par `nvdsosd` et pas par `nvinfer` ?**

  `nvinfer` ne modifie pas l'image (ses caps de sortie sont les mêmes qu'en entrée) : il écrit ses résultats (boîtes,
  classes) dans des **métadonnées** attachées au lot (`NvDsBatchMeta`). Plus tard, le suivi (`nvtracker`) et le classifieur secondaire (un 2e `nvinfer`, exercice 3) ajouteront les leurs, et `nvdsosd` dessinera tout une seule fois, à la fin.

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

**Questions :**
- **(+) Pourquoi DeepStream a-t-il besoin de probabilités et pas de logits ? Que se passerait-il avec `classifier-threshold=0.5` sur des logits ?**

`nvinfer` prend la plus grande valeur de la sortie et la compare à `classifier-threshold` : au-dessus, la classe
  s'affiche sur l'objet ; en dessous, pas d'étiquette. Ce seuil n'a de sens que sur des probabilités (entre 0 et 1,
  de somme 1), et DeepStream n'applique pas la softmax lui-même.
  Les logits vont de -inf à +inf et leur échelle dépend du modèle : le plus grand dépasse presque toujours 0.5, donc
  la classe s'afficherait même quand le modèle hésite (ex. logits car 2.1 / truck 1.9 -> probabilités 0.51 / 0.42).
  La softmax `p_i = exp(z_i) / sum exp(z_j)` rend les sorties positives, de somme 1, sans changer la classe prédite.

- **La softmax change-t-elle la classe prédite ? (Regarde la dernière ligne du test.)**

 Non : l'exponentielle est croissante, et diviser toutes les sorties par la même somme ne change pas leur ordre.
  Le plus grand logit donne donc la plus grande probabilité : même `argmax` (dernière ligne de `test_add_softmax`).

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

Résultat attendu : des lignes `**PERF:` (images par seconde), puis `App run successful`, et ta vidéo dans `/work/deepstream/`, avec des boîtes de couleur. Le moteur du détecteur construit dans l'exemple c est réutilisé : pas d'attente.

b) Le suivi. Dans `[tracker]`, `enable=1`, puis relance avec un autre nom de sortie (`output-file`). Chaque boîte porte maintenant un numéro.

**Questions :**
**- (+) À quoi sert le suivi ? Un identifiant qui change pour un même véhicule : qu'est-ce que ça fausserait au comptage des véhicules (bonus) ?**

Le suivi sert à garder le même identifiant d'une image à l'autre et ne pas compter la meme voiture plusieurs fois si on veut les compter.

**- Pourquoi `width` et `height` de `[streammux]` doivent-elles être celles de la vidéo ? (Indice : `enable-padding=0`.)**

 `nvstreammux` met toutes les images à `width` x `height`. Avec une autre taille, il les redimensionne (et les
  étire, puisque `enable-padding=0`) : le détecteur voit des véhicules déformés ou plus petits, sans aucun message
  d'erreur. Avec la taille de la vidéo, aucun redimensionnement.

**- Les FPS de `**PERF:` : combien d'images par seconde, comparé aux 30 i/s de la vidéo ? Peut-on traiter plusieurs flux en temps réel ?**

  Aucune ligne `**PERF:` au premier essai : l'extrait de 15 s (450 images) est traité en moins d'une seconde, et
  `perf-measurement-interval-sec` n'accepte que des secondes entières (1 au minimum ; `0.1` n'affiche rien).
  Mesure faite en boucle : `[tests]` `file-loop=1`, sortie `fakesink` (`[sink0]` `type=1`), `Ctrl+C` après
  quelques lignes.
  Résultat : ~ 1 535 i/s (détecteur + suivi, 1 GPU RTX A5500, sans encodage), soit 50 fois le temps réel. En théorie,
  une quarantaine de flux à 30 i/s ; en pratique moins, car le décodage (NVDEC), l'encodage et le classifieur
  secondaire ont leur coût. Le multi-flux (bonus) le mesurera.

---

## 3. Ton classifieur en classifieur secondaire

### Le principe

Le classifieur secondaire reçoit chaque boîte du détecteur, **découpe** le véhicule dans l'image, le redimensionne à 224 x 224, le prépare, puis le classe. Sa classe s'affiche après celle du détecteur (`car 12 truck` : détecteur, identifiant, ton classifieur).

**Le point le plus important du chapitre** : la préparation doit être **exactement** celle de l'entraînement (`build_transforms(train=False)` dans [src/trafic/data.py](../../src/trafic/data.py)). Une différence (ordre des couleurs, normalisation faite deux fois, image non étirée) ne plante pas : elle donne de mauvaises classes, sans aucun message. `nvinfer` prépare chaque pixel ainsi :

```
entrée du modèle = net-scale-factor x (pixel - offsets)        (pixel entre 0 et 255)
```

Rappel du #5 : ton ONNX contient déjà la normalisation ImageNet (`NormalizedModel`) et attend des valeurs entre 0 et 1, en RGB.

Le fichier des classes d'un classifieur a un format particulier : **une seule ligne**, les classes séparées par `;`, dans l'ordre des sorties du modèle. (Une ligne par sortie du modèle, pour un modèle à plusieurs sorties ; un détecteur, lui, a une classe par ligne.)

### À faire

a) Écris [configs/deepstream/labels_vehicles.txt](../../configs/deepstream/labels_vehicles.txt) (l'ordre est affiché par `prepare_onnx.py`).

b) Complète les `TODO (exercice 3)` de [configs/deepstream/sgie_vehicles.txt](../../configs/deepstream/sgie_vehicles.txt). Avant d'écrire, remplis ce tableau :

| À l'entraînement (`data.py`, `export.py`) | Paramètre `nvinfer` | Valeur |
|---|---|---|
| `T.Resize((IMG_SIZE, IMG_SIZE))` | `maintain-aspect-ratio` | 0 |
| `ToTensor()` : pixels 0...255 -> 0...1 | `net-scale-factor` | 0.0039 |
| images ouvertes avec `.convert("RGB")` | `model-color-format` | 0 |
| `Normalize(MEAN, STD)` | `offsets` | 0 |
| boîtes d'au moins `MIN_SIZE` pixels (#2) | `input-object-min-width`, `input-object-min-height` | 32 |

c) Dans `app.txt`, `[secondary-gie0]` : `enable=1`. Relance avec un nouveau nom de sortie. Le premier lancement construit le moteur de ton classifieur (1 à 2 minutes).

Résultat attendu : `App run successful`, et sur la vidéo, une 2e étiquette (`car`, `truck`, `bus`, `motor`, `bike`) sur les véhicules assez grands.

**Questions :**

- (+) **Pour chaque ligne du tableau, que se passerait-il avec la mauvaise valeur ?**

  Aucune ne lève d'erreur : le prétraitement diffère de l'entraînement, et seules les classes prédites changent.
  | Mauvaise valeur | Effet | Visible ? |
  |---|---|---|
  | `net-scale-factor=1` | entrées x255, le modèle sature (presque toujours la même classe) | oui, tout de suite |
  | `model-color-format=1` (BGR) | rouge et bleu inversés, plus d'erreurs mais beaucoup de bonnes classes | non, la plus piégeuse |
  | `maintain-aspect-ratio=1` | bandes noires, proportions différentes de l'entraînement | non |
  | `offsets` = la moyenne | normalisation faite deux fois | non, ou peu |
  | `input-object-min-*` mal réglé | étiquettes au hasard sur des boîtes minuscules, ou presque plus d'étiquettes | oui, sur la vidéo |

  Les erreurs silencieuses se repèrent seulement en mesurant : comparer sur des images de val les classes de
  DeepStream et celles de `run_onnx`.

- **Pourquoi classer les boîtes `car` et `bicycle`, et pas les `person` ?**

  Le classifieur ne connaît que 5 véhicules et doit toujours répondre l'un d'eux : un piéton deviendrait `bike` ou
  `motor`. Le seuil ne protège pas : la softmax fait toujours une somme de 1, et sur une image jamais vue (hors
  distribution), le modèle peut être sûr de lui et faux. Classer les `person` coûterait aussi du calcul pour rien.
  Une moto peut sortir du détecteur en `car` ou en `bicycle` : d'où `0;1`.

- **Les véhicules lointains n'ont pas d'étiquette : pourquoi ? Est-ce un défaut ?**

  `input-object-min-width` / `-height` = 32 : en dessous, `nvinfer` ne classe pas l'objet, car le modèle n'a jamais
  vu de découpe plus petite au #2. Ce n'est pas un défaut : mieux vaut pas d'étiquette qu'une étiquette au hasard.
  Le véhicule garde la classe du détecteur (`car`) et son identifiant, et le suivi permet de garder la classe
  trouvée quand il était plus proche (`classifier-async-mode`, bonus).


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
| Temps total, 1er lancement (construction du moteur) | 31,4 s |
| Temps total, avec le moteur en cache | 2,9 s |
| FPS, détecteur seul | ~ 1 590 |
| FPS, détecteur + suivi | ~ 1 590 |
| FPS, détecteur + suivi + classifieur | ~ 1 575 |

Observations sur les 3 extraits (2 ou 3 lignes) : erreurs fréquentes, étiquettes qui changent d'une image à l'autre, objets non classés.

Confusion bus / truck et de nombreux pickup qui sont considéré à tord comme de truck. 
Des piétons et des traffics signs n'ont pas de 2ème classe comme attendu. 

**Questions :**
**- (+) Pourquoi ne pas livrer directement le moteur `.engine` plutôt que l'ONNX ? Quand faut-il le reconstruire ?**

Le moteur est compilé par TensorRT pour une combinaison précise : ce modèle de GPU, cette version de TensorRT
  (donc de DeepStream), cette taille de lot maximale (`batch-size`) et cette précision (`network-mode`). Il ne marche
  pas ailleurs. L'ONNX est portable : on le livre, et chaque machine construit son moteur au premier lancement
  (~ 30 s ici), puis le réutilise (`model-engine-file`).
  À reconstruire quand l'un de ces points change : autre GPU, mise à jour de DeepStream/TensorRT, autre `batch-size`
  ou `network-mode`, ou nouveau modèle (un nouveau champion = un autre ONNX).

**- Une étiquette qui change d'une image à l'autre pour un même identifiant : pourquoi ? Quelle information de DeepStream permettrait de la stabiliser ? (Indice : `classifier-async-mode`.)**

 Le classifieur reclasse l'objet à partir d'une nouvelle découpe (taille, angle, netteté différents) : quand il
  hésite entre deux classes (bus/truck, pickup), une petite différence suffit à changer la réponse. Chaque
  classification est indépendante des précédentes.
  L'identifiant du suivi permet de stabiliser : garder une classe par identifiant au lieu d'une par image.
  `classifier-async-mode=1` classe l'objet en tâche de fond et réutilise le résultat attaché à son identifiant ;
  on peut aussi faire un vote majoritaire sur toutes les images d'un même identifiant (post-traitement).

---

## Bonus

### Bonus : comptage des véhicules uniques par type

**Ce qu'il faut faire :**

1. Créer le dossier de sortie depuis le Dev Container (sinon il appartient à root) :
   `mkdir -p /work/deepstream/kitti`
2. Dans `app.txt`, `[application]` : `kitti-track-output-dir=/work/deepstream/kitti`. Garder `[tracker]`
   `enable=1` (sans identifiant, pas de comptage) et `[tests]` `file-loop=0`.
3. Lancer `deepstream-app` : un fichier par image (450 pour 15 s), une ligne par objet suivi au format KITTI
   (classe, identifiant de suivi, boîte x1 y1 x2 y2...).
4. Compter les **identifiants uniques** par classe (une voiture vue 90 images = 1 voiture) :

```python
import pandas as pd
from pathlib import Path

rows = [[f.stem] + l.split()[:2] for f in Path("/work/deepstream/kitti").glob("*.txt") for l in f.read_text().splitlines()]
df = pd.DataFrame(rows, columns=["image", "classe", "id"])
print(df.groupby("classe")["id"].nunique())                                   # véhicules uniques par classe
print(df[df.classe == "car"].groupby("id")["image"].nunique().sort_values())  # nombre d'images par identifiant
```

Résultat sur un extrait : 29 `car`, 9 `person`, 3 `road_sign`, 1 `bicycle`.

**Limites :**

- **Seule la classe du détecteur** est écrite (`car`, `bicycle`, `person`, `road_sign`) : pas celle de mon
  classifieur. Impossible de compter `truck` ou `bus` ainsi ; `deepstream-app` est une application de
  démonstration. Il faudrait sa propre application (une sonde Python avec `pyds`, ou `deepstream-app` modifié en C).
- **Surestimation** : chaque changement d'identifiant compte un véhicule de plus, et une détection fugace aussi
  (4 identifiants sur 29 vus moins de 15 images). Filtrer les identifiants vus trop peu longtemps.
- **Toute l'image compte** : voitures garées, voitures au loin. Pour compter le trafic, compter au franchissement
  d'une ligne (`nvdsanalytics`).

### Bonus : réglages du classifieur 

- **`classifier-async-mode=1`** : le pipeline n'attend plus le classifieur ; les découpes sont classées en
  parallèle et le résultat est rattaché à l'**identifiant de suivi**, puis affiché sur les images suivantes (le suivi
  est donc obligatoire). Étiquettes plus stables d'une image à l'autre, mais un nouveau véhicule reste quelques
  images sans étiquette. Gain de vitesse invisible ici : le classifieur ne coûte presque rien.
- **`scaling-filter`** : le filtre utilisé par `nvinfer` pour ramener une découpe à 224 x 224. Par défaut (`0`),
  le plus proche voisin ; `1` = bilinéaire, comme `T.Resize` à l'entraînement. Le test hors DeepStream (`run_onnx`,
  `Image.NEAREST` contre `Image.BILINEAR`) a montré un effet faible sur les classes.
- **FP16 / FP32** (`network-mode=2` ou `0`) : la précision de calcul de TensorRT, et donc un autre moteur. Le FP16
  est plus rapide et change rarement la classe prédite d'un classifieur ; vérifié ici, il n'expliquait pas les
  mauvaises étiquettes.

### Bonus : multi-flux

4 extraits traités **ensemble** : `nvstreammux` forme des lots d'une image par source, le détecteur et le
classifieur travaillent sur le lot entier, puis `[tiled-display]` assemble les 4 vidéos en mosaïque 2 x 2.

**Ce qu'il faut changer** (dans une copie, `configs/deepstream/app_4flux.txt`) :

| Section | Réglage | Pourquoi |
|---|---|---|
| `[source0]` à `[source3]` | une section par vidéo, `type=2` et son `uri` | une entrée de `nvstreammux` par source |
| `[streammux]` | `batch-size=4` | un lot = une image de chaque source |
| `[primary-gie]` | `batch-size=4`, `model-engine-file` en commentaire | le moteur du détecteur était construit pour des lots de 1 : nouveau moteur `b4` (28 s au 1er lancement) |
| `[tiled-display]` | `enable=1`, `rows=2`, `columns=2`, `width=1280`, `height=720` | la mosaïque ; chaque vidéo y est réduite à 640 x 360, **après** la détection (aucun effet sur les résultats) |

`**PERF:` affiche alors une colonne par flux.

**Résultats :**

| | Par flux | Total |
|---|---|---|
| 1 flux (`fakesink`) | ~ 1 590 i/s | ~ 1 590 i/s |
| 4 flux (sortie MP4) | ~ 545 i/s | ~ 2 180 i/s |

Chaque flux est 3 fois plus lent, mais le GPU traite 1,4 fois plus d'images au total : un lot de 4 images l'occupe
mieux qu'une image seule. 545 i/s par flux, c'est encore 18 fois le temps réel : un seul GPU suivrait bien plus de
4 caméras. (Comparaison approximative : l'encodage est compté pour 4 flux, pas pour 1.)

**Limites vues :**

- En mosaïque, `deepstream-app` n'écrit pas les textes (classe, identifiant), seulement les boîtes : ils ne
  s'affichent qu'en agrandissant une source d'un clic, sur un écran. Les objets sont bien classés ; seul
  l'affichage change.
- Une clé mal écrite (`hieght`) ne plante pas : `Unknown key` dans le log, et la valeur par défaut s'applique.
  Toujours lire les `WARN` du début.
- **Lots incomplets au début** : avec `batched-push-timeout=40000` (40 ms), `nvstreammux` envoie un lot sans
  attendre les sources pas encore prêtes, qui apparaissent en noir dans la mosaïque. Pour des fichiers, un délai
  plus long (`1000000`, 1 s) donne des lots complets dès la 1re image. Pour des caméras en direct, on garde un
  délai court : mieux vaut un lot incomplet qu'une image en retard.