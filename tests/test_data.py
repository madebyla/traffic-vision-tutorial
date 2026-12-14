"""
Tests du jeu de donnees, sur un faux dossier de decoupes cree dans un dossier temporaire :
ils ne dependent pas de /work et tournent en une seconde.

Lancer : pytest  (ou pytest tests/test_data.py -v pour le detail)
"""

import pytest
import torch
from PIL import Image
from torch.utils.data import DataLoader

from trafic.data import CLASSES, IMG_SIZE, VehicleDataset, build_transforms

N_PER_CLASS = 3


@pytest.fixture
def fake_crops(tmp_path):
    """
    Cree tmp_path/train/<classe>/<n>.jpg : N_PER_CLASS petites images par classe, de tailles differentes.
    pytest fournit tmp_path, un dossier vide, different a chaque test.
    """
    for cls in CLASSES:
        folder = tmp_path / "train" / cls
        folder.mkdir(parents=True)
        for n in range(N_PER_CLASS):
            Image.new("RGB", (40 + 10 * n, 30), color=(n * 50, 100, 200)).save(folder / f"{n}.jpg")
    return tmp_path


def test_len(fake_crops):
    dataset = VehicleDataset("train", root=fake_crops)
    assert len(dataset) == len(CLASSES) * N_PER_CLASS


def test_dataloader_batch(fake_crops):
    # (exercice 2) : un DataLoader avec batch_size=4, sur un VehicleDataset avec build_transforms(train=False),
    # doit donner des images de forme (4, 3, IMG_SIZE, IMG_SIZE) et des labels de forme (4,) et de type torch.int64,
    # alors que les images d'origine n'ont pas toutes la meme taille.
    # Indice : images, labels = next(iter(loader)) ; images.shape se compare a un tuple.
    data_test = VehicleDataset("train", build_transforms(False), root=fake_crops)
    dataload_test = DataLoader(data_test, batch_size=4, shuffle=False, num_workers=0)
    images, labels = next(iter(dataload_test))
    assert images.shape == (4, 3, IMG_SIZE, IMG_SIZE)
    assert labels.shape == (4,)
    assert labels.dtype == torch.int64
