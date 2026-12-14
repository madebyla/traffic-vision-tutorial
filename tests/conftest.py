"""
Fixtures partagees par tous les fichiers de tests.

pytest lit conftest.py tout seul, avant les tests : une fixture definie ici est utilisable
dans test_data.py comme dans test_lit.py, sans import.
"""

import pytest
from PIL import Image

from trafic.data import CLASSES

N_PER_CLASS = 3


@pytest.fixture
def fake_crops(tmp_path):
    """
    Cree tmp_path/<split>/<classe>/<n>.jpg pour les splits train et val :
    N_PER_CLASS petites images par classe, de tailles differentes.
    pytest fournit tmp_path, un dossier vide, different a chaque test.
    """
    for split in ["train", "val"]:
        for cls in CLASSES:
            folder = tmp_path / split / cls
            folder.mkdir(parents=True)
            for n in range(N_PER_CLASS):
                Image.new("RGB", (40 + 10 * n, 30), color=(n * 50, 100, 200)).save(folder / f"{n}.jpg")
    return tmp_path
