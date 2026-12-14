"""Le classifieur : un ResNet-18 pre-entraine sur ImageNet, dont on remplace la derniere couche."""

from torch import nn
from torchvision import models


def build_model(num_classes: int, pretrained: bool = True) -> nn.Module:
    """
    ResNet-18 avec les poids ImageNet (si pretrained), et une derniere couche a num_classes sorties.

    Les poids sont lus dans $TORCH_HOME/hub/checkpoints/ (voir la preparation, exercice 0) :
    torchvision ne les telecharge que s'ils n'y sont pas.
    """
    # (exercice 3)
    # Indices : models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None) ;
    # la derniere couche s'appelle model.fc : regarde son nombre d'entrees (model.fc.in_features)
    # et remplace-la par un nn.Linear(..., num_classes).
    resnet = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)
    input_last_layer = resnet.fc.in_features
    resnet.fc = nn.Linear(input_last_layer, num_classes)
    return resnet