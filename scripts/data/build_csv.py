"""
Transforme les annotations BDD100K (JSON) en un CSV des vehicules : une ligne par vehicule.

Usage : python scripts/data/build_csv.py
Resultat : /work/data/vehicles.csv et la repartition des classes dans le terminal
"""

import json
from pathlib import Path

import pandas as pd

# (exercice 1) : les chemins des annotations de detection
TRAIN_JSON = Path("/datasets/bdd100k/labels/bdd100k_labels_images_train.json")
VAL_JSON = Path("/datasets/bdd100k/labels/bdd100k_labels_images_val.json")

OUT_CSV = Path("/work/data/vehicles.csv")

# (exercice 1) : categorie BDD100K -> notre classe. Les autres categories sont ignorees.
CLASSES = {
    "car": "car",
    "truck": "truck",
    "bus": "bus",
    "motor": "motor",
    "bike": "bike"
}

MIN_SIZE = 32           # Limite courante et de nombreux modele divise l'image par 32, donc en dessous on est sous le pixel.
KEEP_OCCLUDED = True    # oui car courant dans ce qu'on veut detecter
KEEP_TRUNCATED = True   # a garder pour l'instant pour evlaluer la perte
VAL_FRACTION = 0.1      # part des images de train de BDD100K qui part dans notre split val, car val servira au test
SEED = 0


def frame_to_rows(frame: dict) -> list[dict]:
    """
    Renvoie une ligne par vehicule de l'image `frame` (un element du JSON).

    Chaque ligne est un dictionnaire avec les cles :
    image, class, x1, y1, x2, y2, occluded, truncated.
    Les objets dont la categorie n'est pas dans CLASSES sont ignores.
    """

    list_of_obj = []
    elements = frame.get("labels") or []
    for labs in elements:
        obj = {}
        if labs["category"] in CLASSES:
            obj["image"]=frame["name"]
            obj["class"]=CLASSES[labs["category"]] 
            obj["x1"]=labs["box2d"]["x1"]
            obj["y1"]=labs["box2d"]["y1"]
            obj["x2"]=labs["box2d"]["x2"]
            obj["y2"]=labs["box2d"]["y2"]
            obj["occluded"]=labs["attributes"]["occluded"]
            obj["truncated"]=labs["attributes"]["truncated"]
            list_of_obj.append(obj)

    return list_of_obj


def load(json_path: Path) -> pd.DataFrame:
    """Lit un fichier d'annotations et renvoie le tableau de tous ses vehicules."""
    print(f"Lecture de {json_path}...")
    with open(json_path) as f:
        frames = json.load(f)
    rows = [row for frame in frames for row in frame_to_rows(frame)]
    return pd.DataFrame(rows)


def apply_filters(df: pd.DataFrame) -> pd.DataFrame:
    """Garde les vehicules assez grands, et selon KEEP_OCCLUDED / KEEP_TRUNCATED."""
    # Indice : un filtre pandas s'ecrit df[condition], et les conditions se combinent avec & (et), | (ou), ~ (non).
    # Exemple : df[(df.x2 - df.x1) >= MIN_SIZE]
    df = df[(df["occluded"]==False) | (df["occluded"]==KEEP_OCCLUDED)]
    df = df[(df["truncated"]==False) | (df["truncated"]==KEEP_TRUNCATED)]
    df = df[((df.x2 - df.x1) >= MIN_SIZE) & ((df.y2 - df.y1) >= MIN_SIZE)]

    return df


def split_train_val(df: pd.DataFrame) -> pd.DataFrame:
    """
    Remplit la colonne `split` des vehicules du train de BDD100K : "train" ou "val".

    Le tirage se fait PAR IMAGE : tous les vehicules d'une meme image vont dans le meme split.
    """
    # Indices : df["image"].unique(), pd.Series(...).sample(frac=..., random_state=...),
    # df["image"].isin(...)
    images = df["image"].unique() # on garde la liste des images
    tirees = pd.Series(images).sample(frac=VAL_FRACTION, random_state=SEED) #image choisie pour la validation
    df["split"] = "train"                                   # d'abord tout le monde en train
    df.loc[df["image"].isin(tirees), "split"] = "val"       # puis les lignes des images tirees passent en val

    return df


def main():
    train = load(TRAIN_JSON)
    test = load(VAL_JSON)
    test["split"] = "test"
    train = split_train_val(train)

    df = pd.concat([train, test], ignore_index=True)
    print(f"{len(df)} vehicules avant les filtres")
    df = apply_filters(df)
    print(f"{len(df)} vehicules apres les filtres")

    # afficher le nombre de vehicules par classe (lignes) et par split (colonnes).
    from collections import Counter
    #print(Counter(df["class"]).most_common())
    #print(Counter(df["split"]).most_common())
    print(pd.crosstab(df["class"], df["split"]))

    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT_CSV, index=False)
    print(f"-> {OUT_CSV}")


if __name__ == "__main__":
    main()
