# #2 : Données BDD100K

Objectif : transformer les annotations de BDD100K en un jeu d'images de véhicules, une image par véhicule, rangées par split et par classe. C'est ce que lira le classifieur au J2 :

```
/work/data/crops/
|-- train/  car/  truck/  bus/  motor/  bike/
|-- val/    ...
`-- test/   ...
```

Tout se fait dans le Dev Container. Les sorties vont dans `/work/data` (hors du dépôt).

Le découpage en splits :

| Notre split | Vient de | Pourquoi |
|---|---|---|
| `train` | train de BDD100K (90 %) | pour apprendre |
| `val` | train de BDD100K (10 %) | pour régler l'entraînement (époques, taux d'apprentissage) |
| `test` | val de BDD100K | pour la note finale, jamais regardée pendant les réglages |

Le split test de BDD100K n'a pas d'annotations : on ne peut pas s'en servir ici.

---

## 1. Explorer les annotations

a) Trouve les fichiers d'annotations et les images.

```bash
ls -lh /datasets/bdd100k/labels
```

```
-rwxrwxrwx 1 1026 users 1.4G Aug 28  2018 bdd100k_labels_images_train.json
-rwxrwxrwx 1 1026 users 199M Aug 28  2018 bdd100k_labels_images_val.json
-rwxrwxrwx 1 1026 users  27M Sep 27  2022 bdd100k_labels_images_val_night.json
-rwxrwxrwx 1 1026 users 5.1M Sep 27  2022 bdd100k_labels_images_val_rainy.json
```

```bash
ls /datasets/bdd100k/images/100k
```

```
test  train  train.cache  val  val.cache  val_night  val_rainy
```

Un seul JSON par split (ancien format de BDD100K). `val_night` et `val_rainy` sont des extraits de val, les `.cache` viennent d'un autre outil (YOLO) : on les ignore.

b) Ouvre un fichier d'annotations dans Python (`python` dans le terminal, `exit()` pour sortir). Le chargement prend un moment : le fichier pèse des centaines de Mo.

```python
import json
frames = json.load(open("/datasets/bdd100k/labels/bdd100k_labels_images_val.json"))
len(frames)
frames[0].keys()
frames[0]["labels"][0]
```

c) Compte les objets par catégorie.
Indice : `from collections import Counter`, puis une compréhension de liste sur toutes les étiquettes de toutes les images. Attention : certaines images n'ont pas de clé `labels`, ou la valeur `None` (`frame.get("labels") or []`).

```python
from collections import Counter
etiquettes = [label["category"] for image in frames for label in image.get("labels") or []]
Counter(etiquettes).most_common()
```

```
[('car', 102506), ('lane', 75730), ('traffic sign', 34908), ('traffic light', 26885), ('drivable area', 17981), ('person', 13262), ('truck', 4245), ('bus', 1597), ('bike', 1007), ('rider', 649), ('motor', 452), ('train', 15)]
```

**Questions :**

- Combien d'images dans val ? Quelle est la structure d'une image (`name`, `attributes`, `labels`...) et d'une étiquette ?

  10 000 images dans val.
  - Une image : `name`, `attributes` (`weather`, `scene`, `timeofday`), `timestamp`, `labels` (la liste des objets annotés).
  - Une étiquette : `category`, `attributes`, `box2d` (ou `poly2d`), `id`.

  Les catégories `lane` et `drivable area` n'ont pas de `box2d` mais un `poly2d` (une liste de sommets) :

  ```python
  lane = next(label for image in frames for label in image.get("labels") or [] if label["category"] == "lane")
  lane.keys()
  lane
  ```

- Sous quelle forme est la boîte : `x1, y1, x2, y2` ou `x, y, largeur, hauteur` ?

  `x1, y1, x2, y2` : deux coins, en haut à gauche et en bas à droite. La largeur se calcule : `x2 - x1`.

- Quels attributs a chaque objet ? Que veulent dire `occluded` et `truncated` ?

  - `occluded` : un autre objet se trouve devant.
  - `truncated` : l'objet est coupé par le bord de l'image.
  - `trafficLightColor` : pour un feu, sa couleur.

- Quels sont les noms exacts des catégories de véhicules ? Correspondent-ils à nos classes `car`, `truck`, `bus`, `motor`, `bike` ?

  `car`, `truck`, `bus`, `motor`, `bike` et `train` : nos classes ont exactement les mêmes noms. `train` est trop rare (15 exemples), on l'ignore.

- Combien de `car` pour un `bus` ? Qu'est-ce que ça va poser comme problème au classifieur ?

  102 506 `car` pour 1 597 `bus`, soit environ 64 pour 1. Les voitures sont surreprésentées : les bus auront tendance à être pris pour des voitures. Et un modèle qui répondrait toujours " car " aurait une précision globale d'environ 93 % tout en étant inutile : il faudra regarder le F1-score par classe.

- Quelle est la taille des images ? (Indice : `ffprobe` marche aussi sur un `.jpg`.)

  1280 x 720.

Reporte les chemins et les noms de catégories dans les constantes de `build_csv.py`.

---

## 2. Des annotations au CSV : `build_csv.py`

Complète les `TODO` de [build_csv.py](build_csv.py), puis :

```bash
python scripts/data/build_csv.py
```

Le script produit `/work/data/vehicles.csv`, une ligne par véhicule gardé :

| image | split | class | x1 | y1 | x2 | y2 | occluded | truncated |
|---|---|---|---|---|---|---|---|---|

et affiche le nombre de véhicules par classe et par split.

```
874873 véhicules avant les filtres
443131 véhicules après les filtres

split   test   train    val
class
bike     638    4151    480
bus     1201    8043    925
car    50009  314483  34768
motor    289    1707    187
truck   3216   20770   2264
```

**Questions :**

- Combien de véhicules avant et après les filtres ? Quel filtre en retire le plus ?

  - 874 873 véhicules avant les filtres, 443 131 après le filtre sur la taille (-431 742).
  - Filtrer `occluded` ferait perdre en plus 443 131 - 200 647 = 242 484 véhicules.
  - Filtrer `truncated` ferait perdre en plus 443 131 - 365 769 = 77 362 véhicules.

  C'est la taille qui retire le plus, puis l'occlusion, puis la troncature.

- Pourquoi écarter les boîtes trop petites ? Quelle taille minimale as-tu choisie, et pourquoi ?

  32 pixels : c'est une valeur usuelle (COCO appelle " petits " les objets de moins de 32 x 32), et beaucoup de réseaux courants divisent l'image par 32. En dessous, il ne reste pas assez d'information pour reconnaître le type de véhicule.

- Faut-il garder les véhicules `occluded` ? Les `truncated` ? Regarde quelle proportion tu perdrais.

  Je les garde : les filtrer ferait perdre beaucoup d'images, et le classifieur verra ce type de véhicules dans les cas réels.

- Le split `val` est tiré **par image**, pas par véhicule. Que se passerait-il si deux voitures d'une même photo tombaient l'une dans train, l'autre dans val ?

  On aurait quasiment la même image dans les deux splits (même scène, et parfois un morceau du véhicule voisin dans la marge). Le modèle serait évalué sur des choses qu'il a déjà en partie vues, et le score de val serait trop optimiste.

- Pourquoi fixer la graine du tirage (`random_state`) ?

  Pour la reproductibilité : à chaque exécution, le même val est tiré, donc tous les runs sont notés sur les mêmes images et restent comparables.

---

## 3. Découper les véhicules : `crop_vehicles.py`

Complète les `TODO` de [crop_vehicles.py](crop_vehicles.py), puis :

```bash
python scripts/data/crop_vehicles.py
```

Commence par tester sur quelques images (constante `LIMIT`) : le découpage complet prend plusieurs minutes.

Pour regarder des découpes dans VS Code : `code /work/data/crops/train/bus/<fichier>.jpg`, ou ajoute `/work` à l'espace de travail.

**Questions :**

- Ouvre une dizaine de découpes de chaque classe. Les étiquettes sont-elles justes ? Les `motor` et `bike` sont-ils reconnaissables ?

  Pas toujours : de nuit, ou quand l'objet est très petit, on ne les distingue pas bien.

- Pourquoi ajouter une marge autour de la boîte ? Et pourquoi la limiter aux bords de l'image ?

  Les boîtes annotées sont serrées au pixel près. Une petite imprécision peut couper une roue, un rétroviseur ou le haut d'un camion, c'est-à-dire justement des détails qui aident à reconnaître le type de véhicule. La marge garde le véhicule en entier, avec un peu de contexte autour : la route, la hauteur par rapport aux autres véhicules. Au J4, les boîtes viendront du détecteur, moins précis qu'un humain : la marge rend le modèle plus tolérant.

  Si on demande à PIL une zone qui dépasse l'image, il remplit le dépassement avec du noir. Les véhicules au bord de l'image auraient alors une bande noire artificielle. Le modèle pourrait apprendre un faux indice, du genre " bande noire à gauche = souvent un camion " si les camions sont souvent au bord. Cet indice n'existera pas dans DeepStream.

- Pourquoi ouvrir chaque image une seule fois, et pas une fois par véhicule ?

  Ouvrir une image coûte cher : il faut lire environ 100 Ko depuis le NAS (par le réseau), puis décoder le JPEG, c'est-à-dire recalculer 1280 x 720 pixels. Découper, en revanche, ne coûte presque rien. Après les filtres, il reste environ 5 véhicules par image (443 131 véhicules pour 80 000 images). Ouvrir l'image une seule fois divise donc le travail par 5 environ.

- Combien de fichiers par dossier ? Que fait `MAX_PER_CLASS`, et pourquoi ne pas l'appliquer au split `test` ?

  Les nombres de fichiers sont dans le tableau ci-dessous (" Résultat attendu "). Ils correspondent exactement au CSV, après le plafond.

  `MAX_PER_CLASS` évite qu'une classe soit surreprésentée à l'entraînement (`car` et `truck` sont ramenés à 20 000). Au test, en revanche, on veut garder les conditions réelles du terrain, y compris la surreprésentation d'une classe.

- La vérification de fuite passe-t-elle ? Qu'est-ce qu'elle vérifie exactement ?

  Oui. Elle vérifie qu'aucune photo d'origine n'a donné de découpes dans deux splits différents (comparaison des noms d'images). Limite : deux photos différentes d'une même rue ou d'un même trajet ne sont pas détectées.

---

## Résultat attendu

Nombre de découpes par classe et par split (`/work/data/crops`), avec `MIN_SIZE = 32`, `occluded` et `truncated` gardés, `MAX_PER_CLASS = 20000` sur train et val :

| Classe | train | val | test |
|---|---:|---:|---:|
| `car` | 20 000 | 20 000 | 50 009 |
| `truck` | 20 000 | 2 264 | 3 216 |
| `bus` | 8 043 | 925 | 1 201 |
| `bike` | 4 151 | 480 | 638 |
| `motor` | 1 707 | 187 | 289 |

Piège rencontré : une première exécution avait gardé par erreur `KEEP_TRUNCATED = False` (environ 17 % de véhicules en moins). C'est en comparant ce comptage au tableau de `build_csv.py`, qui doivent concorder, que l'erreur s'est vue.
