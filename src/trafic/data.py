"""
Jeu de donnees des decoupes de vehicules : /work/data/crops/<split>/<classe>/*.jpg

Reutilise par la boucle PyTorch (#3), par Lightning (#4) et pour l'export ONNX.
"""

from pathlib import Path

from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms as T

CROPS_DIR = Path("/work/data/crops")

# L'ordre fixe le numero de chaque classe (car = 0, truck = 1...).
# Il ne doit plus jamais changer : le modele, l'ONNX et le fichier des classes de DeepStream en dependent.
CLASSES = ["car", "truck", "bus", "motor", "bike"]

IMG_SIZE = 224
# Moyenne et ecart-type des images d'ImageNet, sur lesquelles le modele a ete pre-entraine.
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]


def build_transforms(train: bool) -> T.Compose:
    """
    Image PIL -> tenseur float de forme (3, IMG_SIZE, IMG_SIZE), normalise avec MEAN et STD.
    En train seulement : des augmentations aleatoires.
    """
    steps = [T.Resize((IMG_SIZE, IMG_SIZE))]  # un tuple = taille exacte : l'image est deformee
    if train:
        steps += [
            T.RandomHorizontalFlip(),                     # miroir gauche-droite, une fois sur deux
            T.ColorJitter(brightness=0.3, contrast=0.3),  # luminosite et contraste au hasard (jour, nuit...)
        ]
    steps += [
        T.ToTensor(),             # image PIL (H, W, 3) en 0...255 -> tenseur (3, H, W) en 0...1
        T.Normalize(MEAN, STD),   # (x - moyenne) / ecart-type, canal par canal
    ]
    return T.Compose(steps)


def class_weights(root: Path = CROPS_DIR, split: str = "train") -> list[float]:
    """
    Un poids par classe, dans l'ordre de CLASSES, pour une perte ponderee (#6) :
    poids = N / (K x n_classe), avec N le nombre total d'images du split, K le nombre de classes
    et n_classe le nombre d'images de la classe (fichiers .jpg de root / split / <classe>).
    Classes de meme taille -> tous les poids valent 1 ; une classe 2 fois plus rare pese 2 fois plus.
    """
    # TODO (exercice 3)
    # 1. compter les .jpg de chaque classe : une liste de 5 nombres, dans l'ordre de CLASSES
    #    (comme dans VehicleDataset : root / split / cls, .glob("*.jpg"))
    # 2. N = leur somme, K = len(CLASSES), puis un poids par classe avec la formule de la docstring
    # Pieges : renvoyer des float Python (pas des tenseurs) : ils iront dans un YAML et dans MLflow ;
    # len(...) sur un glob : il faut d'abord en faire une liste (ou compter avec sum(1 for ... in ...)) ;
    # boucler sur CLASSES directement : enumerate(CLASSES) donne des couples (0, "car"), et root / split / (0, "car")
    # plante ; une liste ne se divise pas (liste / nombre -> TypeError) : un calcul par element, avec une
    # comprehension de liste [... for n in comptes] ; la formule a besoin de N (le total), pas seulement de K.
    raise NotImplementedError


class VehicleDataset(Dataset):
    """Les decoupes d'un split. dataset[i] renvoie (image transformee, numero de la classe)."""

    def __init__(self, split: str, transform=None, root: Path = CROPS_DIR):
        self.transform = transform
        # TODO (exercice 1) : construire self.samples, une liste de couples (chemin, numero de classe),
        # pour toutes les images de root / split / <classe>, pour chaque classe de CLASSES.
        # Indices : CLASSES.index(cls) ou enumerate(CLASSES) ; dossier.glob("*.jpg") ;
        # sorted(...) pour un ordre identique a chaque execution.
        # Pieges : partir de root, pas de CROPS_DIR (le test passe un autre dossier) ;
        # enumerate donne des couples (numero, nom) : les deballer en deux variables ;
        # creer la liste vide avant les boucles, puis .append, sinon elle est ecrasee a chaque tour ;
        # ranger le numero de la classe, pas son nom (CrossEntropyLoss attend des entiers).
        raise NotImplementedError

    def __len__(self) -> int:
        # TODO (exercice 1)
        # Piege : len(...), pas .__len__ (sans parentheses, c'est la methode elle-meme, pas son resultat).
        raise NotImplementedError

    def __getitem__(self, i: int):
        # TODO (exercice 1) : ouvrir l'image (en RGB : .convert("RGB")), appliquer self.transform s'il existe,
        # renvoyer (image, label).
        # Pieges : self.samples[i] est un couple, a deballer avant Image.open ;
        # self.transform est deja construit (c'est le createur du dataset qui choisit train ou val) ;
        # renvoyer (image, label) aussi quand transform vaut None.
        raise NotImplementedError
