"""
Exporte le meilleur modele en ONNX, puis verifie que le fichier donne les memes sorties que PyTorch
sur des images de val.

Usage : python scripts/onnx/export.py
Resultat : /work/models/onnx/vehicle_classifier.onnx
"""

from pathlib import Path

import onnx
import torch
from torch.utils.data import DataLoader, Subset

from trafic.data import MEAN, STD, VehicleDataset, build_transforms
from trafic.export import export_onnx, run_onnx
from trafic.lit import LitClassifier

CKPT = Path("/work/models/cli/best.ckpt")  # ou un checkpoint du #4 (/work/models/lightning/best_16.ckpt...)
ONNX_PATH = Path("/work/models/onnx/vehicle_classifier.onnx")
N_IMAGES = 256  # images de val tirees au hasard pour la verification


def main():
    # 1. Recharger le modele : load_from_checkpoint recree LitClassifier avec ses hparams, puis charge les poids.
    lit = LitClassifier.load_from_checkpoint(CKPT, map_location="cpu")
    model = lit.model.eval()  # le ResNet seul, sans la partie entrainement (perte, metriques)

    # 2. Exporter, puis verifier que le fichier est un ONNX valide.
    export_onnx(model, ONNX_PATH)
    onnx.checker.check_model(onnx.load(ONNX_PATH))
    print(f"Exporte : {ONNX_PATH} ({ONNX_PATH.stat().st_size / 1e6:.1f} Mo)")

    # 3. Un lot de N_IMAGES images de val tirees au hasard (la val est rangee par classe : les premieres
    #    ne seraient que des car). Le DataLoader les donne normalisees, comme a l'entrainement.
    val = VehicleDataset("val", build_transforms(train=False))
    generator = torch.Generator().manual_seed(0)
    indices = torch.randperm(len(val), generator=generator)[:N_IMAGES].tolist()
    images, labels = next(iter(DataLoader(Subset(val, indices), batch_size=N_IMAGES)))

    # TODO (exercice 3) : comparer PyTorch et ONNX sur ce lot
    # - logits PyTorch : le modele recoit les images normalisees (sans calcul de gradient)
    # - logits ONNX : run_onnx recoit les memes images, mais en 0...1 : il faut defaire la normalisation,
    #   images * std + mean, avec std et mean en forme (1, 3, 1, 1) (voir NormalizedModel)
    # - afficher l'ecart maximal (valeur absolue de la difference des logits, le max) et la part
    #   d'images ou les deux donnent la meme classe (argmax), puis l'accuracy de chacun sur ce lot.
    # Pieges : with torch.no_grad() pour PyTorch ; .numpy() pour passer a onnxruntime, torch.from_numpy pour revenir ;
    # comparer des logits (avant softmax), sur le meme lot, dans le meme ordre.
    # Pieges rencontres :
    # - max(...) et abs(...) de Python plantent sur un tenseur 2D : utiliser les methodes du tenseur ;
    # - classe predite = argmax sur la bonne dimension : les logits sont (images, classes). Verifier que le
    #   resultat a la forme (256,), comme labels. Pas besoin de softmax (il ne change pas l'argmax) ;
    # - comparer avec == (& est un ET bit a bit) ; une proportion = booleens -> .float() -> .mean() ;
    # - np n'est pas importe ici : tout se fait avec les methodes des tenseurs ;
    # - calculer d'abord les classes predites dans deux variables, puis afficher chaque valeur avec une
    #   phrase (f-string, formats :.2e et :.1%).
    raise NotImplementedError


if __name__ == "__main__":
    main()
