"""
Fine-tuning d'un ResNet-18 sur les decoupes de vehicules, avec une boucle ecrite a la main, sur 1 GPU.

Usage : python scripts/pytorch/train.py
Resultat : /work/models/pytorch/best.pt (les poids du meilleur modele sur val)
"""

import time
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader

from trafic.data import CLASSES, VehicleDataset, build_transforms
from trafic.model import build_model

OUT_DIR = Path("/work/models/pytorch")

EPOCHS = 5
BATCH_SIZE = 128
LR = 1e-3
NUM_WORKERS = 8
LIMIT_BATCHES = None  # nombre de lots par epoque pour un essai rapide ; None pour tout


def make_loaders() -> tuple[DataLoader, DataLoader]:
    """DataLoader de train (melange, avec augmentations) et de val (dans l'ordre, sans augmentation)."""
    # Indices : VehicleDataset("train", build_transforms(train=True)) ;
    # DataLoader(dataset, batch_size=..., shuffle=..., num_workers=NUM_WORKERS, pin_memory=True)
    data_train = VehicleDataset("train", build_transforms(True))
    dataLoad_train = DataLoader(data_train, batch_size=BATCH_SIZE, shuffle=True, num_workers=NUM_WORKERS, pin_memory=True)
    data_val = VehicleDataset("val", build_transforms(False))
    dataLoad_val = DataLoader(data_val, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS, pin_memory=True)

    return dataLoad_train, dataLoad_val

def train_one_epoch(model, loader, loss_fn, optimizer, device) -> float:
    """Une passe sur tout le train. Renvoie la perte moyenne."""
    model.train()  # active les comportements propres a l'entrainement (BatchNorm, Dropout)
    total_loss, n = 0.0, 0
    for i, (images, labels) in enumerate(loader):
        if LIMIT_BATCHES is not None and i >= LIMIT_BATCHES:
            break
        # (exercice 4) : les 5 etapes d'un pas d'apprentissage
        # 1. envoyer images et labels sur device (.to(device, non_blocking=True))
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        # 2. predire : logits = model(images)
        logits = model(images)
        # 3. calculer la perte avec loss_fn
        loss = loss_fn(logits, labels)
        # 4. remettre les gradients a zero, puis retropropager (loss.backward())
        optimizer.zero_grad()
        loss.backward()
        # 5. mettre a jour les poids (optimizer.step())
        optimizer.step()
        # Puis accumuler : total_loss += loss.item() * len(labels) ; n += len(labels)
        total_loss += loss.item() * len(labels)
        n += len(labels)
    return total_loss / n


@torch.no_grad()  # pas de calcul de gradient : plus rapide, moins de memoire
def evaluate(model, loader, loss_fn, device) -> dict:
    """
    Perte moyenne, precision globale (accuracy), rappel par classe et precision equilibree
    (moyenne des rappels) sur tout le loader.
    """
    model.eval()
    num_classes = len(CLASSES)
    # confusion[vrai, predit] = nombre d'images de la classe " vrai " classees en " predit "
    confusion = torch.zeros(num_classes, num_classes, dtype=torch.int64)
    total_loss, n = 0.0, 0
    for i, (images, labels) in enumerate(loader):
        if LIMIT_BATCHES is not None and i >= LIMIT_BATCHES:
            break
        # (exercice 4) : envoyer sur device, predire (logits), calculer la perte
        # et l'accumuler comme dans train_one_epoch, puis : preds = logits.argmax(dim=1)
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        logits = model(images)
        loss = loss_fn(logits, labels)
        total_loss += loss.item() * len(labels)
        n += len(labels)
        preds = logits.argmax(dim=1)
        # Compte toutes les cases (vrai, predit) du lot d'un coup : le couple (v, p) devient le nombre v * 5 + p
        codes = (labels * num_classes + preds).cpu()
        confusion += torch.bincount(codes, minlength=num_classes**2).reshape(num_classes, num_classes)

    correct = confusion.diag()        # bonnes reponses de chaque classe
    per_class = confusion.sum(dim=1)  # nombre d'images de chaque classe (somme de chaque ligne)
    recall = correct / per_class      # part des images de chaque classe bien reconnues
    return {
        "loss": total_loss / n,
        "acc": (correct.sum() / per_class.sum()).item(),
        "balanced_acc": recall.mean().item(),  # moyenne des rappels : chaque classe compte autant
        "recall": recall.tolist(),
        "confusion": confusion,
    }


def main():
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"Appareil : {device}")

    train_loader, val_loader = make_loaders()
    print(f"{len(train_loader.dataset)} images en train, {len(val_loader.dataset)} en val")

    # (exercice 3) : le modele (sur device), la perte (nn.CrossEntropyLoss) et l'optimiseur
    # (torch.optim.AdamW(model.parameters(), lr=LR))
    model = build_model(len(CLASSES), pretrained=True).to(device)
    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    best = 0.0
    for epoch in range(EPOCHS):
        start = time.time()
        # (exercice 4) : entrainer une epoque, evaluer sur val, afficher
        # " epoque, perte train, perte val, acc val, acc equilibree val, duree " ;
        # si l'acc equilibree bat le record : la retenir et enregistrer
        # torch.save(model.state_dict(), OUT_DIR / "best.pt")
        train_loss  = train_one_epoch(model, train_loader, loss_fn, optimizer, device) 
        val_res = evaluate(model, val_loader, loss_fn, device)
        end = time.time()
        print(
            f"Epoque {epoch + 1}/{EPOCHS} | "
            f"perte train {train_loss:.3f} | perte val {val_res['loss']:.3f} | "
            f"acc val {val_res['acc']:.1%} | acc equilibree val {val_res['balanced_acc']:.1%} | "
            f"{end - start:.0f} s"
        )
        if best < val_res["balanced_acc"]:
            best = val_res["balanced_acc"]
            torch.save(model.state_dict(), OUT_DIR / "best.pt")
    # (exercice 5) : recharger best.pt (model.load_state_dict(torch.load(...))),
    # reevaluer sur val, afficher le rappel de chaque classe (avec son nom, zip(CLASSES, ...))
    # et la matrice de confusion.
    # Mettre EPOCH = 0 pour arriver la sans reentrainement
    model.load_state_dict(torch.load(OUT_DIR / "best.pt", weights_only=True, map_location=device))
    val_res = evaluate(model, val_loader, loss_fn, device)
    for name, r in zip(CLASSES, val_res["recall"]):
        print(f"{name:6} {r:.1%}")
    print(val_res["confusion"])

if __name__ == "__main__":
    main()
