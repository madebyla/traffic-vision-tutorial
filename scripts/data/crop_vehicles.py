"""
Decoupe chaque vehicule du CSV en une petite image, rangee par split et par classe.

Usage : python scripts/data/crop_vehicles.py
Resultat : /work/data/crops/<split>/<classe>/<image>_<n>.jpg
"""

import shutil
from pathlib import Path

import pandas as pd
from PIL import Image

CSV = Path("/work/data/vehicles.csv")
# (exercice 1) : le dossier qui contient les sous-dossiers train/ et val/ des images
IMAGES_DIR = Path("/datasets/bdd100k/images/100k")
OUT_DIR = Path("/work/data/crops")

MARGIN = 0.1           # marge ajoutee autour de la boite, en proportion de sa taille
MAX_PER_CLASS = 20000  # nombre maximal de vehicules par classe, dans les splits train et val
LIMIT = None             # nombre d'images a traiter pour un essai ; None pour tout traiter
SEED = 0


def image_path(image: str, split: str) -> Path:
    """Chemin de l'image d'origine : notre split test vient du val de BDD100K."""
    bdd_split = "val" if split == "test" else "train"
    return IMAGES_DIR / bdd_split / image


def crop_box(x1: float, y1: float, x2: float, y2: float, width: int, height: int) -> tuple[int, int, int, int]:
    """
    Agrandit la boite de MARGIN de chaque cote, sans sortir de l'image (width x height).
    Renvoie des entiers (left, top, right, bottom), le format attendu par Image.crop.
    """
    # Indices : la marge horizontale vaut MARGIN * (x2 - x1) ; max(0, ...) et min(width, ...)
    horizontal_margin = MARGIN * (x2 - x1)
    vertical_margin = MARGIN * (y2 - y1)
    return (int(max(x1 - horizontal_margin,0)), int(max(y1-vertical_margin,0))
            , int(min(x2 + horizontal_margin, width)), int(min(y2 + vertical_margin, height)))


def cap_classes(df: pd.DataFrame) -> pd.DataFrame:
    """Garde au plus MAX_PER_CLASS vehicules par (split, classe), sauf dans le split test."""
    # Indices : separer test du reste, puis df.groupby(["split", "cls"]),
    # et pour chaque groupe g : g.sample(n=min(len(g), MAX_PER_CLASS), random_state=SEED).
    # pd.concat pour recoller les morceaux.
    df_train_val=df[(df["split"]=="train") | (df["split"]=="val")]
    df_test=df[df["split"]=="test"]

    list_of_df = [df_test]
    for (split, clas), g in df_train_val.groupby(["split", "cls"]):
        print(split, clas, len(g))
        list_of_df.append(g.sample(n=min(len(g), MAX_PER_CLASS), random_state=SEED))

    return pd.concat(list_of_df)


def check_no_leak(df: pd.DataFrame):
    """Verifie qu'aucune image d'origine n'apparait dans deux splits differents."""
    # Indice : un ensemble (set) des images par split, puis l'intersection (&) de chaque paire.
    images_test=set(df[df["split"]=="test"]["image"])
    images_train=set(df[df["split"]=="train"]["image"])
    images_val=set(df[df["split"]=="val"]["image"])

    assert not (images_test & images_train), "Train and Test have images in common"
    assert not (images_test & images_val), "Val and Test have images in common"
    assert not (images_val & images_train), "Train and Val have images in common"


def main():
    # `class` est un mot reserve de Python : on renomme la colonne en `cls` pour ecrire row.cls
    df = pd.read_csv(CSV).rename(columns={"class": "cls"})
    df = cap_classes(df)
    check_no_leak(df)

    # Repartir d'un dossier vide, pour ne pas melanger avec un essai precedent
    shutil.rmtree(OUT_DIR, ignore_errors=True)
    for split in df["split"].unique():
        for cls in df["cls"].unique():
            (OUT_DIR / split / cls).mkdir(parents=True, exist_ok=True)

    groups = list(df.groupby("image"))
    if LIMIT is not None:
        groups = groups[:LIMIT]

    for i, (image, vehicles) in enumerate(groups):
        if i % 1000 == 0:
            print(f"{i}/{len(groups)} images")
        # ouvrir l'image une seule fois, puis pour chaque vehicule (vehicles.itertuples()) :
        # calculer la boite avec crop_box, decouper (Image.crop) et enregistrer dans
        # OUT_DIR / row.split / row.cls / f"{Path(image).stem}_{n}.jpg"  (n = numero du vehicule dans l'image)
        img = Image.open(image_path(image, vehicles["split"].iloc[0]))      
        width, height = img.size     
        for n, row in enumerate(vehicles.itertuples()) : 
            left, top, right, bottom = crop_box(row.x1, row.y1, row.x2, row.y2, width, height)
            new_image = img.crop((left, top, right, bottom))
            new_image.save(OUT_DIR / row.split / row.cls / f"{Path(image).stem}_{n}.jpg")


    # afficher le nombre de fichiers dans chaque dossier OUT_DIR / split / classe
    # Indice : len(list(dossier.iterdir()))
    from build_csv import CLASSES
    for split in df["split"].unique():
        for classes in df["cls"].unique():
            dossier = OUT_DIR / split / classes
            print(split, classes, ":", len(list(dossier.iterdir())))

if __name__ == "__main__":
    main()
