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
# TODO : trouver les fichiers .json de détection de train et de val
ls /datasets/bdd100k/images
# TODO : trouver le dossier des images train et val (100k, pas 10k)
```

Selon la version de BDD100K, les annotations sont un gros JSON par split ou rangées dans des sous-dossiers. Ignore les variantes (nuit, pluie...) et les fichiers `.cache` laissés par d'autres outils.

b) Ouvre un fichier d'annotations dans Python (`python` dans le terminal, `exit()` pour sortir). Le chargement prend un moment : le fichier pèse des centaines de Mo. Prends celui de val : celui de train occupe plusieurs Go une fois chargé.

```python
import json
frames = json.load(open("/datasets/bdd100k/labels/..."))   # TODO : le fichier de val, plus petit
len(frames)
frames[0].keys()
frames[0]["labels"][0]
```

c) Compte les objets par catégorie.
Indice : `from collections import Counter`, puis une compréhension de liste sur toutes les étiquettes de toutes les images. Attention : certaines images n'ont pas de clé `labels`, ou la valeur `None` (`frame.get("labels") or []`).

Une compréhension de liste à deux boucles s'écrit avec les `for` dans le même ordre que des boucles imbriquées :

```python
noms = [eleve for classe in classes for eleve in classe["eleves"]]
```

Vérifie que les noms de variables concordent d'un bout à l'autre de la ligne.

```python
# TODO
```

Pour trouver le premier objet d'une catégorie et l'afficher en entier : `next(label for image in frames for label in image.get("labels") or [] if label["category"] == "...")`. Regarde si **tous** les objets ont une `box2d`.

**Questions :**
- Combien d'images dans val ? Quelle est la structure d'une image (`name`, `attributes`, `labels`...) et d'une étiquette ?
- Sous quelle forme est la boîte : `x1, y1, x2, y2` ou `x, y, largeur, hauteur` ?
- Quels attributs a chaque objet ? Que veulent dire `occluded` et `truncated` ?
- Quels sont les noms exacts des catégories de véhicules ? Correspondent-ils à nos classes `car`, `truck`, `bus`, `motor`, `bike` ?
- Combien de `car` pour un `bus` ? Qu'est-ce que ça va poser comme problème au classifieur ? Dans quel sens se feront les confusions ? Quelle précision globale aurait un modèle qui répond toujours `car` ?
- Quelle est la taille des images ? (Indice : `ffprobe` marche aussi sur un `.jpg`.)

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

Pour tester une fonction sans lancer tout le script, depuis `scripts/data` : `from build_csv import frame_to_rows`, puis `frame_to_rows(frames[0])`.

**Questions :**
- Combien de véhicules avant et après les filtres ? Quel filtre en retire le plus ? (Pour isoler un filtre, désactive les autres le temps d'une exécution.)
- Pourquoi écarter les boîtes trop petites ? Quelle taille minimale as-tu choisie, et pourquoi ? Argumente par ce qu'on voit dans une découpe et par ce que fait un réseau de neurones, pas par une proportion de l'image. Pour mesurer ce que chaque classe perd selon le seuil :
  ```python
  for seuil in [16, 32, 48]:
      print(seuil, df[(df.x2 - df.x1 >= seuil) & (df.y2 - df.y1 >= seuil)]["class"].value_counts().to_dict())
  ```
- Faut-il garder les véhicules `occluded` ? Les `truncated` ? Regarde quelle proportion tu perdrais (une somme de booléens divisée par leur nombre donne une proportion). Pense aussi à ce que le classifieur verra au J4.
- Le split `val` est tiré **par image**, pas par véhicule. Que se passerait-il si deux voitures d'une même photo tombaient l'une dans train, l'autre dans val ?
- Pourquoi fixer la graine du tirage (`random_state`) ?

---

## 3. Découper les véhicules : `crop_vehicles.py`

Complète les `TODO` de [crop_vehicles.py](crop_vehicles.py), puis :

```bash
python scripts/data/crop_vehicles.py
```

Commence par tester sur quelques images (constante `LIMIT`) : le découpage complet prend plusieurs minutes. Pour le lancement complet, en arrière-plan :

```bash
nohup sh -c "python scripts/data/build_csv.py && python scripts/data/crop_vehicles.py" > /work/data/run.log 2>&1 &
tail -f /work/data/run.log
```

Une fois fini, compare le nombre de fichiers par dossier au tableau de `build_csv.py` : ils doivent concorder (au plafond près). S'ils ne concordent pas, vérifie les constantes de `build_csv.py`.

Pour regarder des découpes dans VS Code : `code /work/data/crops/train/bus/<fichier>.jpg`, ou ajoute `/work` à l'espace de travail.

**Questions :**
- Ouvre une dizaine de découpes de chaque classe. Les étiquettes sont-elles justes ? Les `motor` et `bike` sont-ils reconnaissables ?
- Pourquoi ajouter une marge autour de la boîte ? (Pense aux boîtes serrées, et à celles que fournira le détecteur au J4.) Et pourquoi la limiter aux bords de l'image ? (Que fait PIL d'une zone qui dépasse ?)
- Pourquoi ouvrir chaque image une seule fois, et pas une fois par véhicule ? Qu'est-ce qui coûte cher, et combien de fois plus de travail sinon ?
- Combien de fichiers par dossier ? Que fait `MAX_PER_CLASS`, et pourquoi ne pas l'appliquer au split `test` ? (Que doit mesurer le test ?)
- La vérification de fuite passe-t-elle ? Qu'est-ce qu'elle compare exactement, et qu'est-ce qu'elle ne peut pas détecter ?

---

## Résultat attendu

Le tableau de répartition (classes x splits) à recopier ici :

```
TODO
```
