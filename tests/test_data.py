"""
Tests du jeu de donnees, sur un faux dossier de decoupes (la fixture fake_crops, dans conftest.py) :
ils ne dependent pas de /work et tournent en une seconde.

Lancer : pytest  (ou pytest tests/test_data.py -v pour le detail)
"""

import torch
from torch.utils.data import DataLoader

from trafic.data import CLASSES, IMG_SIZE, VehicleDataset, build_transforms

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
