"""
Lancer l'entrainement Lightning depuis des fichiers YAML, sans modifier le code (fourni).

LightningCLI lit les parametres de __init__ de LitClassifier (section model:) et de VehicleDataModule
(section data:), et ceux du Trainer (section trainer:). Chaque reglage peut venir d'un YAML ou de la ligne
de commande ; le dernier donne gagne.

Usage :
    python scripts/lightning/cli.py fit --config configs/base.yaml
    python scripts/lightning/cli.py fit --config configs/base.yaml --trainer.max_epochs 2
    python scripts/lightning/cli.py fit --config configs/base.yaml --config configs/essai_rapide.yaml
    python scripts/lightning/cli.py fit --config configs/base.yaml --print_config   (affiche la config finale, sans lancer)
    python scripts/lightning/cli.py validate --config configs/base.yaml --ckpt_path /work/models/cli/best.ckpt

Avec MLflow (#6), en ajoutant configs/mlflow.yaml :
    python scripts/lightning/cli.py fit --config configs/base.yaml --config configs/mlflow.yaml \
        --trainer.logger.init_args.run_name reference

Resultat : /work/models/cli/best.ckpt, et selon le logger :
- CSVLogger : /work/models/cli/lightning_logs/version_<n>/ (metrics.csv et config.yaml) ;
- MLFlowLogger : un run dans MLflow (parametres, metriques, config.yaml, et le modele ONNX apres fit).
"""

import torch
from lightning.pytorch.cli import LightningCLI

from trafic.lit import LitClassifier, VehicleDataModule
from trafic.tracking import MlflowSaveConfigCallback, log_onnx


def main():
    torch.set_float32_matmul_precision("high")  # comme dans train.py (coeurs Tensor)
    cli = LightningCLI(LitClassifier, VehicleDataModule, save_config_callback=MlflowSaveConfigCallback)
    if cli.subcommand == "fit":
        log_onnx(cli.trainer)  # ne fait rien sans MLFlowLogger


if __name__ == "__main__":
    main()
