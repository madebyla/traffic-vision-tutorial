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

    def setup(self, stage : str):
        """
        Appelee par le Trainer avant d'entrainer (stage = "fit") ou de valider (stage = "validate").
        En multi-GPU (#5), elle sera appelee dans chaque processus : c'est la qu'on cree les datasets, pas dans __init__.
        """
        # (exercice 1) : creer self.train_set et self.val_set (des VehicleDataset)
        # Pieges : passer root=self.root (le test utilise un faux dossier) ;
        # les augmentations en train seulement.
        self.train_set = VehicleDataset("train", build_transforms(train=True), root=self.root)
        self.val_set = VehicleDataset("val", build_transforms(train=False), root=self.root)

    def train_dataloader(self) -> DataLoader:
        # (exercice 1) : le DataLoader de train, comme dans make_loaders du #3
        # Piege : self.batch_size et self.num_workers, pas les constantes du #3.
        return DataLoader(self.train_set, batch_size=self.batch_size, shuffle=True, num_workers=self.num_workers, pin_memory=True)


    def val_dataloader(self) -> DataLoader:
        # (exercice 1)
        return DataLoader(self.val_set, batch_size=self.batch_size, shuffle=False, num_workers=self.num_workers, pin_memory=True)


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

        # (exercice 2) : self.model (build_model) et self.loss_fn (la perte du #3)
        self.model = build_model(num_classes, self.hparams.pretrained)
        # (#6, exercice 3) : une perte ponderee quand class_weights est donne (None = pas de ponderation),
        # avec l'argument weight de nn.CrossEntropyLoss : un tenseur d'un poids par classe (torch.tensor(...)).
        # Pieges : pas de .to(device) : la perte range weight comme un buffer (register_buffer, #5), il suit le modele
        # sur le GPU ; une liste vide ou None = pas de ponderation (if class_weights: ...).
        if class_weights is not None:
            self.loss_fn = nn.CrossEntropyLoss(weight=torch.tensor(class_weights))
        else:
            self.loss_fn = nn.CrossEntropyLoss()

        # (exercice 2) : trois metriques de val avec torchmetrics, qui remplacent la matrice de confusion du #3 :
        # self.val_acc          : MulticlassAccuracy(num_classes=..., average="micro")  (bonnes reponses / total)
        # self.val_balanced_acc : MulticlassAccuracy(num_classes=..., average="macro")  (moyenne des rappels)
        # self.val_recall       : MulticlassRecall(num_classes=..., average=None)       (un rappel par classe)
        # Piege : les creer ici, en attributs de self, pour que Lightning les deplace sur le GPU avec le modele.
        self.val_acc = MulticlassAccuracy(num_classes=num_classes, average="micro")
        self.val_balanced_acc = MulticlassAccuracy(num_classes=num_classes, average="macro")
        self.val_recall = MulticlassRecall(num_classes=num_classes, average=None) 

    def forward(self, x):
        return self.model(x)

    def training_step(self, batch, batch_idx):
        """Un pas d'entrainement sur un lot. Renvoie la perte : Lightning fait zero_grad, backward et step."""
        # (exercice 2) : deballer le lot, predire, calculer la perte,
        # l'enregistrer : self.log("train_loss", loss, on_step=False, on_epoch=True, prog_bar=True), la renvoyer.
        # Piege : pas de .to(device), ni de zero_grad / backward / step ici.
        images, labels = batch
        logits = self(images)
        loss = self.loss_fn(logits, labels)
        self.log("train_loss", loss, on_step=False, on_epoch=True, prog_bar=True)
        return loss

    def validation_step(self, batch, batch_idx):
        """Un lot de val : la perte et les metriques. Lightning a deja mis le modele en eval et desactive les gradients."""
        # (exercice 2) : deballer, predire, calculer la perte et l'enregistrer sous "val_loss",
        # puis preds = logits.argmax(dim=1) et mettre a jour les metriques : self.val_acc(preds, labels), etc.
        # Enregistre val_acc et val_balanced_acc en passant l'objet metrique lui-meme :
        # self.log("val_balanced_acc", self.val_balanced_acc, prog_bar=True)
        # Lightning calcule alors la valeur sur toute l'epoque, pas sur le dernier lot, puis remet le compteur a zero.
        # Pieges : les noms enregistres ici sont ceux que surveilleront les callbacks (exercice 3), a l'identique ;
        # val_recall ne s'enregistre pas ici (un vecteur ne passe pas dans self.log) : seulement la mise a jour,
        # self.val_recall.update(preds, labels).
        images, labels = batch
        logits = self(images)
        val_loss = self.loss_fn(logits, labels)
        preds = logits.argmax(dim=1)
        self.val_acc(preds, labels)
        self.val_balanced_acc(preds, labels)
        self.val_recall.update(preds, labels)
        # (#6, exercice 3) : sync_dist=True, pour qu'en DDP val_loss soit la moyenne des GPU et pas celle
        # d'un seul (EarlyStopping la surveille). Sans effet sur 1 GPU.
        self.log("val_loss", val_loss, prog_bar=True, sync_dist=True)
        self.log("val_acc", self.val_acc, prog_bar=True)
        self.log("val_balanced_acc", self.val_balanced_acc, prog_bar=True)

        
    def on_validation_epoch_end(self):
        """Fin de la val : le rappel de chaque classe, enregistre sous son nom (val_recall_car...)."""
        recall = self.val_recall.compute()  # un rappel par classe, calcule sur toute l'epoque
        for name, r in zip(CLASSES, recall):
            self.log(f"val_recall_{name}", r)
        self.val_recall.reset()  # sinon l'epoque suivante s'ajouterait a celle-ci

    def configure_optimizers(self):
        # (exercice 2) : renvoyer l'optimiseur du #3
        # Piege : self.hparams.lr (range par save_hyperparameters), et les parametres de self.
        return torch.optim.AdamW(self.parameters(), lr=self.hparams.lr)
