"""
Test des briques Lightning, sur le faux dossier de decoupes (la fixture fake_crops, dans conftest.py) :
un entrainement eclair sur CPU, sans les vraies donnees ni les poids pre-entraines.

Lancer : pytest  (ou pytest tests/test_lit.py -v pour le detail)
"""

import lightning as L

from trafic.lit import LitClassifier, VehicleDataModule


def test_fast_dev_run(fake_crops):
    # (exercice 3) : un Trainer(fast_dev_run=True, accelerator="cpu") doit pouvoir faire trainer.fit
    # avec un VehicleDataModule sur fake_crops et un LitClassifier, puis on verifie que
    # "train_loss" et "val_balanced_acc" sont dans trainer.callback_metrics (les dernieres valeurs enregistrees).
    # fast_dev_run=True : 1 lot de train et 1 lot de val, sans checkpoint ni logger, pour verifier que tout s'enchaine.
    # Pieges : pretrained=False (un test ne doit pas dependre du fichier des poids) ;
    # batch_size=4 et num_workers=0, comme dans test_data.py.

    datamodule = VehicleDataModule(batch_size=4, num_workers=0, root=fake_crops)
    model = LitClassifier(pretrained=False)
    trainer = L.Trainer(fast_dev_run=True, accelerator="cpu")
    trainer.fit(model, datamodule=datamodule)
    assert "train_loss" in trainer.callback_metrics
    assert "val_balanced_acc" in trainer.callback_metrics


