"""
Test des briques Lightning, sur le faux dossier de decoupes (la fixture fake_crops, dans conftest.py) :
un entrainement eclair sur CPU, sans les vraies donnees ni les poids pre-entraines.

Lancer : pytest  (ou pytest tests/test_lit.py -v pour le detail)
"""

import lightning as L

from trafic.lit import LitClassifier, VehicleDataModule


def test_fast_dev_run(fake_crops):
    # TODO (exercice 3) : un Trainer(fast_dev_run=True, accelerator="cpu") doit pouvoir faire trainer.fit
    # avec un VehicleDataModule sur fake_crops et un LitClassifier, puis on verifie que
    # "train_loss" et "val_balanced_acc" sont dans trainer.callback_metrics (les dernieres valeurs enregistrees).
    # fast_dev_run=True : 1 lot de train et 1 lot de val, sans checkpoint ni logger, pour verifier que tout s'enchaine.
    # Pieges : pretrained=False (un test ne doit pas dependre du fichier des poids) ;
    # batch_size=4 et num_workers=0, comme dans test_data.py ;
    # le parametre du dossier s'appelle root (Path est son type, pas son nom) ;
    # ce Trainer n'a rien a voir avec celui de train.py : ni callbacks, ni logger, ni constantes (elles n'existent pas ici) ;
    # sans assert, le test verifie seulement que rien ne plante.
    raise NotImplementedError
