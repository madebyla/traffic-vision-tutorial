"""
Transforme les annotations BDD100K (JSON) en un CSV des vehicules : une ligne par vehicule.

Usage : python scripts/data/build_csv.py
Resultat : /work/data/vehicles.csv et la repartition des classes dans le terminal
"""

import json
from pathlib import Path

import pandas as pd

# TODO (exercice 1) : les chemins des annotations de detection
TRAIN_JSON = Path("/datasets/bdd100k/labels/...")
VAL_JSON = Path("/datasets/bdd100k/labels/...")

OUT_CSV = Path("/work/data/vehicles.csv")

# TODO (exercice 1) : categorie BDD100K -> notre classe. Les autres categories sont ignorees.
CLASSES = {
    "car": "car",
    # ...
}

# Verifie ces trois valeurs avant le lancement final : une valeur d'essai oubliee fausse tout le jeu.
MIN_SIZE = 32           # TODO : a justifier. Largeur et hauteur minimales de la boite, en pixels
KEEP_OCCLUDED = True    # TODO : a decider, chiffres a l'appui
KEEP_TRUNCATED = False  # TODO : a decider, chiffres a l'appui
VAL_FRACTION = 0.1      # part des images de train de BDD100K qui part dans notre split val
SEED = 0


def frame_to_rows(frame: dict) -> list[dict]:
    """
    Renvoie une ligne par vehicule de l'image `frame` (un element du JSON).

    Chaque ligne est un dictionnaire avec les cles :
    image, class, x1, y1, x2, y2, occluded, truncated.
    Les objets dont la categorie n'est pas dans CLASSES sont ignores.
    """
    # TODO
    # Indices :
    # - `frame` est UNE image (un dictionnaire), pas la liste des images : boucle sur SES etiquettes.
    # - `labels` peut manquer ou valoir None : `frame.get("labels") or []` donne toujours une liste.
    # - `in` sur un dictionnaire teste ses cles.
    # - La classe a ecrire est la valeur de CLASSES, pas la categorie brute.
    # - Une ligne est un dictionnaire {} ; on les accumule dans une liste [].
    raise NotImplementedError


def load(json_path: Path) -> pd.DataFrame:
    """Lit un fichier d'annotations et renvoie le tableau de tous ses vehicules."""
    print(f"Lecture de {json_path}...")
    with open(json_path) as f:
        frames = json.load(f)
    rows = [row for frame in frames for row in frame_to_rows(frame)]
    return pd.DataFrame(rows)


def apply_filters(df: pd.DataFrame) -> pd.DataFrame:
    """Garde les vehicules assez grands, et selon KEEP_OCCLUDED / KEEP_TRUNCATED."""
    # TODO
    # Indice : un filtre pandas s'ecrit df[condition], et les conditions se combinent avec & (et), | (ou), ~ (non).
    # Exemple : df[(df.x2 - df.x1) >= MIN_SIZE]
    # Attention :
    # - df[condition] RENVOIE un nouveau tableau, il ne modifie pas df.
    # - `and` / `or` ne marchent pas sur une colonne pandas.
    # - & et | passent avant les comparaisons : une parenthese autour de chaque comparaison.
    raise NotImplementedError


def split_train_val(df: pd.DataFrame) -> pd.DataFrame:
    """
    Remplit la colonne `split` des vehicules du train de BDD100K : "train" ou "val".

    Le tirage se fait PAR IMAGE : tous les vehicules d'une meme image vont dans le meme split.
    """
    # TODO
    # Indices : df["image"].unique(), pd.Series(...).sample(frac=..., random_state=...),
    # df["image"].isin(...)
    # Etapes : 1) la liste des images sans doublons ; 2) en tirer VAL_FRACTION au hasard ;
    # 3) tout le monde en "train", puis les lignes des images tirees en "val".
    # Pour modifier seulement certaines lignes d'une colonne : df.loc[lignes, "colonne"] = valeur
    raise NotImplementedError


def main():
    train = load(TRAIN_JSON)
    test = load(VAL_JSON)
    test["split"] = "test"
    train = split_train_val(train)

    df = pd.concat([train, test], ignore_index=True)
    print(f"{len(df)} vehicules avant les filtres")
    df = apply_filters(df)
    print(f"{len(df)} vehicules apres les filtres")

    # TODO : afficher le nombre de vehicules par classe (lignes) et par split (colonnes).
    # Indice : pd.crosstab, qui prend les colonnes elles-memes (pas leurs noms).
    # Dans un script, rien ne s'affiche sans print.

    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT_CSV, index=False)
    print(f"-> {OUT_CSV}")


if __name__ == "__main__":
    main()
