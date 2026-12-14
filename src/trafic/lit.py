"""
Les briques Lightning : les donnees (LightningDataModule) et le modele avec son entrainement (LightningModule).

Elles reprennent data.py et model.py sans les modifier. Reutilisees par LightningCLI et DDP (#5) et par MLflow (#6).
"""

from pathlib import Path

import lightning as L  # le paquet " lightning ", pas l'ancien " pytorch_lightning " : ne pas melanger les deux
import torch
from torch import nn
from torch.utils.data import DataLoader
from torchmetrics.classification import MulticlassAccuracy, MulticlassRecall

from trafic.data import CLASSES, CROPS_DIR, VehicleDataset, build_transforms
from trafic.model import build_model


class VehicleDataModule(L.LightningDataModule):
    """Les donnees de train et de val, et la facon de les regrouper en lots : make_loaders du #3."""

    def __init__(self, batch_size: int = 128, num_workers: int = 8, root: Path = CROPS_DIR):
        super().__init__()
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.root = root

    def setup(self, stage: str):
        """
        Appelee par le Trainer avant d'entrainer (stage = "fit") ou de valider (stage = "validate").
        En multi-GPU (#5), elle sera appelee dans chaque processus : c'est la qu'on cree les datasets, pas dans __init__.
        """
        # TODO (exercice 1) : creer self.train_set et self.val_set (des VehicleDataset)
        # Pieges : passer root=self.root (le test utilise un faux dossier) ;
        # les augmentations en train seulement ;
        # self. devant les noms, sinon les datasets disparaissent a la fin de setup (les loaders en ont besoin) ;
        # ne pas retirer le parametre stage, meme inutilise : le Trainer appelle setup("fit") (sinon TypeError).
        raise NotImplementedError

    def train_dataloader(self) -> DataLoader:
        # TODO (exercice 1) : le DataLoader de train, comme dans make_loaders du #3
        # Piege : self.batch_size et self.num_workers, pas les constantes du #3.
        raise NotImplementedError

    def val_dataloader(self) -> DataLoader:
        # TODO (exercice 1)
        # Piege : c'est la val, relis tes reponses du #3 sur shuffle.
        raise NotImplementedError


class LitClassifier(L.LightningModule):
    """
    Le ResNet-18 du #3, plus ce que faisait la boucle : la perte, un pas d'entrainement, l'evaluation, l'optimiseur.
    Lightning se charge du reste (appareil, boucle, train/eval, no_grad, zero_grad, backward, step).
    """

    def __init__(self, lr: float = 1e-3, pretrained: bool = True, class_weights: list[float] | None = None):
        super().__init__()
        # Range lr, pretrained et class_weights dans self.hparams, et les enregistre dans le checkpoint :
        # le modele pourra etre recree a l'identique depuis le fichier (#5, export ONNX).
        # Avec MLFlowLogger (#6), ils deviennent aussi les parametres du run.
        self.save_hyperparameters()
        num_classes = len(CLASSES)

        # TODO (exercice 2) : self.model (build_model) et self.loss_fn (la perte du #3)
        # Pieges : passer le parametre pretrained, pas True en dur (le test cree le modele sans les poids) ;
        # utiliser num_classes ; pas d'optimiseur ici (il a sa propre methode, plus bas) ; pas de .to(device).
        #
        # TODO (#6, exercice 3) : self.loss_fn devient une perte ponderee quand class_weights est donne
        # (None = pas de ponderation, comme avant) : un if / else autour de la ligne de self.loss_fn.
        # Avec poids : l'argument weight de nn.CrossEntropyLoss, un tenseur d'un poids par classe (torch.tensor(...)).
        # D'ou viennent les poids : LightningCLI passe la liste de configs/poids_classes.yaml (section model:) ;
        # sans ce YAML, class_weights vaut None.
        # Pieges : pas de .to(device) : la perte range weight comme un buffer (register_buffer, #5), il suit le modele
        # sur le GPU ; une liste vide ou None = pas de ponderation (if class_weights: ...).

        # TODO (exercice 2) : trois metriques de val avec torchmetrics, qui remplacent la matrice de confusion du #3 :
        # self.val_acc          : MulticlassAccuracy(num_classes=..., average="micro")  (bonnes reponses / total)
        # self.val_balanced_acc : MulticlassAccuracy(num_classes=..., average="macro")  (moyenne des rappels)
        # self.val_recall       : MulticlassRecall(num_classes=..., average=None)       (un rappel par classe)
        # Piege : les creer ici, en attributs de self, pour que Lightning les deplace sur le GPU avec le modele.
        # Retire le raise une fois tout ecrit, sinon l'objet ne se cree jamais.
        raise NotImplementedError

    def forward(self, x):
        return self.model(x)

    def training_step(self, batch, batch_idx):
        """Un pas d'entrainement sur un lot. Renvoie la perte : Lightning fait zero_grad, backward et step."""
        # TODO (exercice 2) : deballer le lot, predire, calculer la perte,
        # l'enregistrer : self.log("train_loss", loss, on_step=False, on_epoch=True, prog_bar=True), la renvoyer.
        # Pieges : pas de .to(device), ni de zero_grad / backward / step, ni de model.train() ici ;
        # sans return loss, Lightning saute backward et step SANS ERREUR : le modele n'apprend rien ;
        # self(images) passe par forward ; batch_idx reste dans la signature meme inutilise.
        raise NotImplementedError

    def validation_step(self, batch, batch_idx):
        """Un lot de val : la perte et les metriques. Lightning a deja mis le modele en eval et desactive les gradients."""
        # TODO (exercice 2) : deballer, predire, calculer la perte et l'enregistrer sous "val_loss",
        # puis preds = logits.argmax(dim=1) et mettre a jour les metriques : self.val_acc(preds, labels), etc.
        # Enregistre val_acc et val_balanced_acc en passant l'objet metrique lui-meme :
        # self.log("val_balanced_acc", self.val_balanced_acc, prog_bar=True)
        # Lightning calcule alors la valeur sur toute l'epoque, pas sur le dernier lot, puis remet le compteur a zero.
        # Pieges : les noms enregistres ici sont ceux que surveilleront les callbacks (exercice 3), a l'identique ;
        # val_recall ne s'enregistre pas ici (un vecteur ne passe pas dans self.log) : seulement la mise a jour,
        # self.val_recall.update(preds, labels).
        # Trois phases : predire et calculer la perte ; mettre a jour les 3 metriques (self.val_recall seul, sans
        # parentheses, ne fait rien) ; trois self.log (val_loss, val_acc, val_balanced_acc). Pas de return.
        #
        # TODO (#6, exercice 3) : ajouter sync_dist=True au self.log de val_loss, pour qu'en DDP val_loss soit la
        # moyenne des GPU et pas celle d'un seul (EarlyStopping la surveille). Sans effet sur 1 GPU.
        # Pourquoi seulement val_loss : val_acc et val_balanced_acc sont des objets torchmetrics, qui additionnent
        # eux-memes les compteurs des GPU ; val_loss est un simple tenseur. L'oubli est silencieux : pas d'erreur,
        # juste une val_loss calculee sur la moitie de la val.
        raise NotImplementedError

    def on_validation_epoch_end(self):
        """Fin de la val : le rappel de chaque classe, enregistre sous son nom (val_recall_car...)."""
        recall = self.val_recall.compute()  # un rappel par classe, calcule sur toute l'epoque
        for name, r in zip(CLASSES, recall):
            self.log(f"val_recall_{name}", r)
        self.val_recall.reset()  # sinon l'epoque suivante s'ajouterait a celle-ci

    def configure_optimizers(self):
        # TODO (exercice 2) : renvoyer l'optimiseur du #3
        # Piege : self.hparams.lr (range par save_hyperparameters), et les parametres de self ;
        # le renvoyer (return) : c'est le Trainer qui appelle cette methode et s'en sert.
        raise NotImplementedError
