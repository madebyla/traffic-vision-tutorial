"""
Tests du jeu de donnees, sur un faux dossier de decoupes (la fixture fake_crops, dans conftest.py) :
ils ne dependent pas de /work et tournent en une seconde.

Lancer : pytest  (ou pytest tests/test_data.py -v pour le detail)
"""

import pytest
import torch
from torch.utils.data import DataLoader

from trafic.data import CLASSES, IMG_SIZE, VehicleDataset, build_transforms, class_weights

N_PER_CLASS = 3  # doit rester egal a celui de conftest.py


def test_len(fake_crops):
    dataset = VehicleDataset("train", root=fake_crops)
    assert len(dataset) == len(CLASSES) * N_PER_CLASS


def test_dataloader_batch(fake_crops):
    # TODO (exercice 2) : un DataLoader avec batch_size=4, sur un VehicleDataset avec build_transforms(train=False),
    # doit donner des images de forme (4, 3, IMG_SIZE, IMG_SIZE) et des labels de forme (4,) et de type torch.int64,
    # alors que les images d'origine n'ont pas toutes la meme taille.
    # Indice : images, labels = next(iter(loader)) ; images.shape se compare a un tuple.
    # Pieges : fake_crops n'est pas une fonction a appeler, c'est deja le chemin du faux dossier
    # (pytest execute la fixture avant le test) ; la fixture cree les splits "train" et "val", prends "train" ;
    # pas de hasard dans un test (train=False, shuffle=False) ; num_workers=0 suffit.
    raise NotImplementedError


def test_class_weights(fake_crops):
    # Fourni (#6, exercice 3) : verifie class_weights sur le faux dossier.
    # Classes de meme taille (3 images chacune) : tous les poids valent 1.
    assert class_weights(fake_crops) == pytest.approx([1.0] * len(CLASSES))

    # On retire 2 des 3 images de bike : 13 images en tout, dont 1 bike.
    # bike : 13 / (5 x 1) = 2,6 ; les autres : 13 / (5 x 3) ~ 0,867.
    for path in sorted((fake_crops / "train" / "bike").glob("*.jpg"))[:2]:
        path.unlink()
    assert class_weights(fake_crops) == pytest.approx([13 / 15] * 4 + [13 / 5])
