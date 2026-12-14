"""
Le meme fine-tuning qu'au #3 (scripts/pytorch/train.py), avec Lightning, sur 1 GPU.

Usage : python scripts/lightning/train.py
Resultat : /work/models/lightning/best.ckpt (le meilleur modele sur val) et les metriques de chaque epoque
dans /work/models/lightning/lightning_logs/version_<n>/metrics.csv
"""

import time
from pathlib import Path

import lightning as L
import torch
from lightning.pytorch.callbacks import EarlyStopping, ModelCheckpoint
from lightning.pytorch.loggers import CSVLogger

from trafic.data import CLASSES
from trafic.lit import LitClassifier, VehicleDataModule

OUT_DIR = Path("/work/models/lightning")

MAX_EPOCHS = 0       # un maximum : EarlyStopping peut arreter avant
BATCH_SIZE = 128
LR = 1e-3
NUM_WORKERS = 8
PRECISION = "32-true"  # puis "16-mixed" (exercice 4)
LIMIT_BATCHES = None   # nombre de lots par epoque pour un essai rapide ; None pour tout


def main():
    L.seed_everything(0)  # meme tirage aleatoire a chaque execution (poids de fc, melange, augmentations)
    # Les coeurs Tensor du GPU calculent plus vite en float32 un peu moins precis : sans cette ligne, Lightning le suggere.
    torch.set_float32_matmul_precision("high")

    datamodule = VehicleDataModule(batch_size=BATCH_SIZE, num_workers=NUM_WORKERS)
    model = LitClassifier(lr=LR)

    # (exercice 3) : les callbacks, le logger et le Trainer
    # - ModelCheckpoint : garder le meilleur modele selon l'accuracy equilibree de val, dans OUT_DIR/best.ckpt
    #   (dirpath=..., filename="best", monitor=..., mode=...)
    # - EarlyStopping : arreter si la perte de val ne baisse plus pendant 3 epoques (monitor=..., mode=..., patience=...)
    # - CSVLogger(OUT_DIR) : les metriques de chaque epoque dans un fichier CSV
    # - L.Trainer(accelerator="gpu", devices=1, max_epochs=..., precision=..., callbacks=[...], logger=...,
    #             limit_train_batches=LIMIT_BATCHES, limit_val_batches=LIMIT_BATCHES)
    # Pieges : monitor reprend exactement un nom passe a self.log dans lit.py ;
    # mode="max" pour une accuracy, "min" pour une perte ;
    # sans logger ni dirpath, Lightning ecrit dans le dossier courant, donc dans le depot ;
    # au 2e lancement, ModelCheckpoint ecrit best-v1.ckpt a cote de best.ckpt (enable_version_counter=False l'evite).
    
    checkpoint = ModelCheckpoint(dirpath=OUT_DIR, filename="best", monitor="val_balanced_acc", mode="max", enable_version_counter=False)
    early_stop = EarlyStopping(monitor="val_loss", mode="min", patience=3)
    trainer = L.Trainer(
    accelerator="gpu", devices=1, max_epochs=MAX_EPOCHS, precision=PRECISION,
    callbacks=[checkpoint, early_stop], logger=CSVLogger(OUT_DIR),
    limit_train_batches=LIMIT_BATCHES, limit_val_batches=LIMIT_BATCHES)

    start = time.time()
    trainer.fit(model, datamodule=datamodule)
    duration = time.time() - start
    epochs = trainer.current_epoch  # le nombre d'epoques effectuees (EarlyStopping a pu arreter avant MAX_EPOCHS)
    if epochs > 0:
        # Une estimation : la duree totale compte aussi le demarrage et la sanity check
        print(f"{epochs} epoques en {duration:.0f} s, soit {duration / epochs:.0f} s par epoque")
        print(f"Memoire GPU max : {torch.cuda.max_memory_allocated() / 1e9:.1f} Go")
    # (exercice 5) : reevaluer le meilleur modele sur val, avec trainer.validate(..., ckpt_path="best"),
    # puis afficher l'accuracy, l'accuracy equilibree et le rappel de chaque classe.
    # Indices : trainer.validate renvoie une liste avec un dictionnaire par loader de val : results[0]["val_acc"] ;
    # les rappels sont enregistres sous f"val_recall_{name}", pour name dans CLASSES.
    out = trainer.validate(model, datamodule=datamodule,ckpt_path=OUT_DIR / "best_16.ckpt", verbose=False)[0]
    print(f"\n 16 mixed : acc val {out['val_acc']:.1%} | acc equilibree val {out['val_balanced_acc']:.1%}")
    for cls in CLASSES:
        print(f"  {cls:6} {out[f'val_recall_{cls}']:.1%}")
    
    out = trainer.validate(model, datamodule=datamodule,ckpt_path=OUT_DIR / "best_32.ckpt")[0]
    print(f"\n 32 true : acc val {out['val_acc']:.1%} | acc equilibree val {out['val_balanced_acc']:.1%}")
    for cls in CLASSES:
        print(f"  {cls:6} {out[f'val_recall_{cls}']:.1%}")
    

if __name__ == "__main__":
    main()
