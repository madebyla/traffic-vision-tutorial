"""
Test de l'export ONNX, sur un modele sans poids pre-entraines : rapide, sans /work ni GPU.

Lancer : pytest  (ou pytest tests/test_export.py -v pour le detail)
"""

import numpy as np
import torch

from trafic.data import CLASSES, IMG_SIZE
from trafic.export import NormalizedModel, export_onnx, run_onnx
from trafic.model import build_model


def test_onnx_matches_pytorch(tmp_path):
    # (exercice 2) : exporter build_model(len(CLASSES), pretrained=False) dans tmp_path / "model.onnx",
    model_py = build_model(len(CLASSES), pretrained=False)
    export_onnx(model_py, tmp_path / "model.onnx")
    # puis, sur un lot de 3 images aleatoires en 0...1 (torch.rand), verifier que :
    images = torch.rand(3, 3, IMG_SIZE, IMG_SIZE) # batch de 3 images
    out = run_onnx(tmp_path / "model.onnx", images.numpy())
    # - la sortie ONNX a la forme (3, len(CLASSES)), alors que l'export a ete fait avec un lot de 1 ;
    assert out.shape == (3, len(CLASSES))
    # - les logits ONNX et ceux de NormalizedModel(model) en PyTorch sont egaux a 1e-4 pres
    #   (np.testing.assert_allclose(onnx, pytorch, atol=1e-4)).
    pt_model = NormalizedModel(model_py).eval()
    with torch.no_grad():
        out_py = pt_model(images)
    np.testing.assert_allclose(out, out_py.numpy(), atol=1e-4)
    # Pieges : model.eval() avant de comparer (sinon BatchNorm calcule sur le lot) ; torch.no_grad() ;
    # NormalizedModel cote PyTorch, puisque le fichier ONNX contient la normalisation ;
    # images.numpy() pour run_onnx.
