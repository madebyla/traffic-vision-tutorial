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
# TODO (exercice 1) : le dossier qui contient les sous-dossiers train/ et val/ des images
IMAGES_DIR = Path("/datasets/bdd100k/images/...")
OUT_DIR = Path("/work/data/crops")

MARGIN = 0.1           # marge ajoutee autour de la boite, en proportion de sa taille
MAX_PER_CLASS = 20000  # nombre maximal de vehicules par classe, dans les splits train et val
LIMIT = 50             # nombre d'images a traiter pour un essai ; None pour tout traiter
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
    # TODO
    # Indices : la marge horizontale vaut MARGIN * (x2 - x1) ; max(0, ...) et min(width, ...).
    # Attention : MARGIN est une proportion, pas des pixels ; x est borne par la largeur,
    # y par la hauteur ; les coordonnees du JSON sont decimales (int(...)).
    raise NotImplementedError


def cap_classes(df: pd.DataFrame) -> pd.DataFrame:
    """Garde au plus MAX_PER_CLASS vehicules par (split, classe), sauf dans le split test."""
    # TODO
    # Indices : separer test du reste, puis df.groupby(["split", "cls"]),
    # et pour chaque groupe g : g.sample(n=min(len(g), MAX_PER_CLASS), random_state=SEED).
    # pd.concat pour recoller les morceaux.
    # La boucle : for (split, cls), g in ....groupby([...]):
    # g.sample(...) RENVOIE un nouveau tableau. Ranger les morceaux dans une liste,
    # puis un seul pd.concat(liste) a la fin (df.append n'existe plus en pandas 2).
    raise NotImplementedError


def check_no_leak(df: pd.DataFrame):
    """Verifie qu'aucune image d'origine n'apparait dans deux splits differents."""
    # TODO
    # Indice : un ensemble (set) des images par split, puis l'intersection (&) de chaque paire.
    # Sans set(...), & sur deux colonnes pandas est un ET ligne par ligne, pas une intersection.
    # Un ensemble vide est faux dans un test. Et assert s'ecrit sans parentheses : assert condition, "message"
    raise NotImplementedError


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
        # TODO : ouvrir l'image une seule fois, puis pour chaque vehicule (vehicles.itertuples()) :
        # calculer la boite avec crop_box, decouper (Image.crop) et enregistrer dans
        # OUT_DIR / row.split / row.cls / f"{Path(image).stem}_{n}.jpg"  (n = numero du vehicule dans l'image)
        # Indices :
        # - `vehicles` = les lignes du CSV de cette image ; son split : vehicles["split"].iloc[0], et image_path(...).
        # - Image.open(...), puis img.size donne (largeur, hauteur), dans cet ordre.
        # - img.crop prend UN argument : un tuple (left, top, right, bottom). crop_box est ta fonction, pas celle de PIL.
        # - for n, row in enumerate(vehicles.itertuples()):  (ne reutilise pas `i`)
        # - Un Path s'assemble avec /, pas avec +.
        # Attention a l'indentation : seul le print est dans le `if` ci-dessus.

    # TODO : afficher le nombre de fichiers dans chaque dossier OUT_DIR / split / classe
    # Indice : len(list(dossier.iterdir())), avec les memes boucles que la creation des dossiers.
    # Compare ces nombres au tableau de build_csv.py (apres plafond) : ils doivent concorder.


if __name__ == "__main__":
    main()
