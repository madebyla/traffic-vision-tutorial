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


class VehicleDataset(Dataset):
    """Les decoupes d'un split. dataset[i] renvoie (image transformee, numero de la classe)."""

    def __init__(self, split: str, transform=None, root: Path = CROPS_DIR):
        self.transform = transform
        self.samples = []
        # Construire self.samples, une liste de couples (chemin, numero de classe),
        # pour toutes les images de root / split / <classe>, pour chaque classe de CLASSES.
        # Indices : CLASSES.index(cls) ou enumerate(CLASSES) ; dossier.glob("*.jpg") ;
        # sorted(...) pour un ordre identique a chaque execution.
        for label, cls in enumerate(CLASSES):
            for file in sorted(Path(root,split,cls).glob("*.jpg")):
                self.samples.append((file, label))


    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, i: int):
        # Ouvrir l'image (en RGB : .convert("RGB")), appliquer self.transform s'il existe,
        # renvoyer (image, label).
        path, label = self.samples[i]
        I = Image.open(path).convert("RGB")
        if self.transform is not None:
            img = self.transform(I)
        else :
            img = I
        return img, label


