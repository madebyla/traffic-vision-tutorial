"""
Prepare le classifieur pour DeepStream (#7, exercice 1). A lancer dans le conteneur train (Dev Container) :
1. telecharge le modele " champion " depuis le Model Registry de MLflow (#6, bonus) ;
2. lui ajoute une couche Softmax a la sortie (add_softmax, src/trafic/export.py) ;
3. verifie le fichier obtenu avec onnxruntime.

Usage : python scripts/deepstream/prepare_onnx.py
Resultat : /work/models/deepstream/vehicle_classifier.onnx, lu par configs/deepstream/sgie_vehicles.txt
"""

import tempfile
from pathlib import Path

import mlflow
import numpy as np

from trafic.data import CLASSES, IMG_SIZE
from trafic.export import add_softmax, run_onnx

MODEL_NAME = "vehicle_classifier"
ALIAS = "champion"
OUT_DIR = Path("/work/models/deepstream")      # le classifieur et, au 1er lancement de DeepStream, son moteur TensorRT
ONNX_PATH = OUT_DIR / "vehicle_classifier.onnx"
VIDEO_DIR = Path("/work/deepstream")            # les videos produites par DeepStream


def download_champion(dst: Path) -> Path:
    """
    Telecharge la version du modele qui porte l'alias ALIAS dans le dossier dst.
    Renvoie le chemin du fichier .onnx telecharge.
    """
    # TODO (exercice 1)
    # - l'adresse d'un modele par son alias : f"models:/{MODEL_NAME}@{ALIAS}" (comme au #6, bonus Model Registry)
    # - mlflow.artifacts.download_artifacts(artifact_uri=..., dst_path=str(dst)) telecharge le " modele MLflow "
    #   et renvoie le dossier telecharge (un texte) ; dedans : MLmodel et model.onnx
    # Piege : renvoyer le chemin du fichier .onnx (un Path), pas celui du dossier.
    # Pieges rencontres :
    # - garder ce que renvoie download_artifacts dans une variable : c'est le seul moyen de connaitre le dossier ;
    # - ce dossier est un TEXTE : "texte" / "nom" plante (TypeError) ; le convertir d'abord avec Path(...) ;
    # - un Path n'a pas de methode append : on ajoute un element au chemin avec l'operateur / ;
    # - le nom du fichier dans le dossier est fixe par le format " modele MLflow " (pas un chemin en dur) ;
    #   pour ne pas en dependre : Path(...).glob("*.onnx") liste les .onnx du dossier, next(...) prend le premier.
    raise NotImplementedError


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    VIDEO_DIR.mkdir(parents=True, exist_ok=True)  # cree ici pour appartenir a l'utilisateur dev, pas a root (DeepStream)

    # 1. Quelle version est le champion, et de quel run vient-elle ?
    version = mlflow.MlflowClient().get_model_version_by_alias(MODEL_NAME, ALIAS)
    print(f"{MODEL_NAME}@{ALIAS} : version {version.version}, run {version.run_id}")

    # 2. Telecharger dans un dossier temporaire (efface a la sortie du with), puis ajouter la softmax.
    with tempfile.TemporaryDirectory() as tmp:
        src = download_champion(Path(tmp))
        add_softmax(src, ONNX_PATH)
    print(f"Ecrit : {ONNX_PATH} ({ONNX_PATH.stat().st_size / 1e6:.1f} Mo)")

    # 3. Verifier : 4 images aleatoires en 0...1 -> 4 lignes de probabilites, de somme 1.
    images = np.random.default_rng(0).random((4, 3, IMG_SIZE, IMG_SIZE), dtype=np.float32)
    probs = run_onnx(ONNX_PATH, images)
    print(f"Sortie : forme {probs.shape}, sommes par image {np.round(probs.sum(axis=1), 4)}")
    print(f"Ordre des classes (a recopier dans configs/deepstream/labels_vehicles.txt) : {';'.join(CLASSES)}")


if __name__ == "__main__":
    main()
