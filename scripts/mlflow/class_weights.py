"""
Affiche le nombre d'images de train par classe et les poids de la perte ponderee, a recopier dans
configs/poids_classes.yaml (fourni, utilise class_weights de src/trafic/data.py).

Usage : python scripts/mlflow/class_weights.py
"""

from trafic.data import CLASSES, CROPS_DIR, class_weights


def main():
    for cls in CLASSES:
        n = len(list((CROPS_DIR / "train" / cls).glob("*.jpg")))
        print(f"{cls:>6} : {n:>6} images")

    weights = class_weights()
    print("\nA recopier dans configs/poids_classes.yaml :\n")
    print("model:")
    print(f"  class_weights: [{', '.join(f'{w:.3f}' for w in weights)}]")


if __name__ == "__main__":
    main()
