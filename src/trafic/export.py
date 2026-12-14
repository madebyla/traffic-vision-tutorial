"""
Export du classifieur au format ONNX, et execution du fichier avec onnxruntime pour le verifier.

Le fichier ONNX recoit des images RGB de 224 x 224 en valeurs 0...1, **non normalisees** : la normalisation
ImageNet (MEAN, STD) est faite a l'interieur du fichier, par NormalizedModel. Raison : au #7, DeepStream
prepare les images avec un seul facteur d'echelle pour les 3 canaux (net-scale-factor) et ne sait pas
diviser chaque canal par un ecart-type different. Il lui suffira de diviser par 255.
"""

from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
from torch import nn

from trafic.data import CLASSES, IMG_SIZE, MEAN, STD


class NormalizedModel(nn.Module):
    """Le modele, precede de la normalisation ImageNet : entree en 0...1, sortie = logits (fourni)."""

    def __init__(self, model: nn.Module):
        super().__init__()
        self.model = model
        # register_buffer : des tenseurs qui suivent le modele (.to, export ONNX), mais que l'optimiseur ne modifie pas.
        # Forme (1, 3, 1, 1) : une valeur par canal, recopiee sur tout le lot et toute l'image.
        self.register_buffer("mean", torch.tensor(MEAN).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(STD).view(1, 3, 1, 1))

    def forward(self, x):
        return self.model((x - self.mean) / self.std)


def export_onnx(model: nn.Module, path: Path) -> None:
    """
    Exporte NormalizedModel(model) dans path. Entree "input" de forme (lot, 3, IMG_SIZE, IMG_SIZE),
    sortie "logits" de forme (lot, nombre de classes), avec une taille de lot variable.
    """
    # (exercice 2)
    # 1. envelopper : NormalizedModel(model), le passer en eval() (BatchNorm figee)
    model = NormalizedModel(model).eval() # attention, a faire dans cet order car NormalizedModule remet le model en mode train
    # 2. un exemple d'entree : torch.rand(1, 3, IMG_SIZE, IMG_SIZE), valeurs 0...1 comme le recevra le fichier
    #    (l'export fait passer cet exemple dans le modele et enregistre les operations rencontrees)
    example = torch.rand(1, 3, IMG_SIZE, IMG_SIZE)
    # 3. torch.onnx.export(modele, exemple, path,
    #        input_names=["input"], output_names=["logits"],
    #        dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}},  # dimension 0 = taille de lot variable
    #        opset_version=17, dynamo=False)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(model, example, path,
            input_names=["input"], output_names=["logits"],
            dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}},  # dimension 0 = taille de lot variable
            opset_version=17, dynamo=False)
    # Pieges : creer le dossier parent s'il n'existe pas (path.parent.mkdir(parents=True, exist_ok=True)) ;
    # sans dynamic_axes, le fichier n'accepte que des lots de la taille de l'exemple (1) ;
    # dynamo=False choisit l'exporteur classique, celui qui comprend dynamic_axes.

def run_onnx(path: Path, images: np.ndarray) -> np.ndarray:
    """Execute le fichier ONNX sur le CPU. images : float32 (lot, 3, IMG_SIZE, IMG_SIZE) en 0...1. Renvoie les logits."""
    # (exercice 2)
    # Indices : session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"]) ;
    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    # session.run(None, {"input": images}) renvoie une liste avec une sortie par nom de sortie : prendre la premiere.
    # Pieges : onnxruntime veut des tableaux numpy, pas des tenseurs torch ; en float32 (pas float64).
    images = np.asarray(images, dtype=np.float32)
    output = session.run(None, {"input": images})
    return output[0]


def add_softmax(src: Path, dst: Path) -> None:
    """
    Copie le fichier ONNX src dans dst en ajoutant une couche Softmax a la sortie (#7) :
    la sortie s'appelle "probs", de forme (lot, nombre de classes), et donne des probabilites
    (positives, de somme 1 pour chaque image) au lieu des logits. L'entree ne change pas.

    Pourquoi : le classifieur de DeepStream (nvinfer) lit la sortie comme des probabilites et compare la plus grande
    a classifier-threshold. Il n'applique pas de softmax lui-meme : avec des logits, le seuil n'a pas de sens.
    """
    # (exercice 1)
    # 1. model = onnx.load(src), puis graph = model.graph ; la sortie actuelle s'appelle graph.output[0].name ("logits")
    model = onnx.load(src)
    onnx_graph = model.graph
    last_layer = onnx_graph.output[0].name # aka "logits"
    # 2. un noeud Softmax qui lit "logits" et produit "probs" :
    #    onnx.helper.make_node("Softmax", inputs=[...], outputs=["probs"], axis=...), ajoute au graphe avec graph.node.append(...)
    softmax_node = onnx.helper.make_node("Softmax", inputs=[last_layer], outputs=["probs"], axis=1)
    onnx_graph.node.append(softmax_node)
    # 3. declarer "probs" comme sortie, a la place de "logits" :
    #    del graph.output[:] (vide la liste des sorties), puis graph.output.append(
    #        onnx.helper.make_tensor_value_info("probs", onnx.TensorProto.FLOAT, ["batch", len(CLASSES)]))
    del onnx_graph.output[:] # vide la liste des sorties declarees
    onnx_graph.output.append(onnx.helper.make_tensor_value_info("probs", onnx.TensorProto.FLOAT, ["batch", len(CLASSES)]))
    # 4. onnx.checker.check_model(model), puis onnx.save(model, dst) (creer dst.parent avant, comme dans export_onnx)
    # Pieges : axis = la dimension des classes, pas celle du lot (forme (lot, classes)) ; garder le nom "batch"
    # pour la dimension libre ; "logits" ne disparait pas, il devient un resultat intermediaire du graphe.
    onnx.checker.check_model(model)
    dst.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, dst)
