"""
Le lien entre l'entrainement et MLflow (#6) : ce que LightningCLI n'envoie pas tout seul au run.

- MlflowSaveConfigCallback (fourni) : la config finale (config.yaml) enregistree dans le run MLflow ;
- log_onnx : le meilleur modele exporte en ONNX et enregistre dans le run, avec son score.

Utilises par scripts/lightning/cli.py.
"""

from pathlib import Path

import lightning as L
from lightning.pytorch.cli import SaveConfigCallback
from lightning.pytorch.loggers import MLFlowLogger

from trafic.export import export_onnx
from trafic.lit import LitClassifier

import mlflow, onnx

ONNX_DIR = Path("/work/models/mlflow")  # copie locale des fichiers ONNX : /work/models/mlflow/<run_id>/


class MlflowSaveConfigCallback(SaveConfigCallback):
    """
    Avec MLFlowLogger, la config finale va dans le run MLflow (onglet Artifacts -> config.yaml).
    Avec un autre logger (CSVLogger), comportement habituel : config.yaml dans lightning_logs/version_<n>/ (fourni).

    Pourquoi : MLFlowLogger n'a pas de dossier local quand MLflow est un serveur (http://...), et le
    SaveConfigCallback d'origine plante faute de dossier ou ecrire config.yaml.
    """

    def setup(self, trainer: L.Trainer, pl_module: L.LightningModule, stage: str) -> None:
        if not isinstance(trainer.logger, MLFlowLogger):
            super().setup(trainer, pl_module, stage)
            return
        if trainer.is_global_zero:  # en DDP, un seul processus ecrit
            config = self.parser.dump(self.config, skip_none=False)  # la config finale, en texte YAML
            trainer.logger.experiment.log_text(trainer.logger.run_id, config, "config.yaml")


def log_onnx(trainer: L.Trainer) -> None:
    """
    Apres trainer.fit : exporte le meilleur checkpoint en ONNX et l'enregistre dans le run MLflow
    (onglet Artifacts -> onnx/vehicle_classifier.onnx), avec la metrique best_val_balanced_acc.
    Ne fait rien sans MLFlowLogger.
    """
    # En DDP, ce code tourne dans chaque processus : un seul doit exporter et envoyer (fourni).
    if not isinstance(trainer.logger, MLFlowLogger) or not trainer.is_global_zero:
        return

    # (exercice 2)
    # 1. le meilleur checkpoint et son score, gardes par ModelCheckpoint :
    #    trainer.checkpoint_callback.best_model_path (un texte) et .best_model_score (un tenseur)
    my_model_path = trainer.checkpoint_callback.best_model_path

    if not my_model_path:
        print("log_onnx : aucun checkpoint, rien a exporter")
        return
    run_id = trainer.logger.run_id
    my_best_score = trainer.checkpoint_callback.best_model_score
    # 2. recharger le modele comme dans scripts/onnx/export.py (#5) : LitClassifier.load_from_checkpoint(..., map_location="cpu"),
    #    puis export_onnx(lit.model, chemin) avec chemin = ONNX_DIR / run_id / "vehicle_classifier.onnx"
    lit = LitClassifier.load_from_checkpoint(my_model_path, map_location="cpu")
    model = lit.model.eval() 
    my_onnx_model_path = ONNX_DIR / run_id / "vehicle_classifier.onnx"
    export_onnx(model, my_onnx_model_path)
    # 3. l'envoyer au run : client = trainer.logger.experiment (un MlflowClient), run_id = trainer.logger.run_id
    #    client.log_artifact(run_id, str(chemin), artifact_path="onnx")
    #    client.log_metric(run_id, "best_val_balanced_acc", float(score))
    # Pieges : le client demande toujours le run_id en premier argument (contrairement a mlflow.log_metric) ;
    # log_artifact veut un chemin en texte ; best_model_score est un tenseur : float(...) pour MLflow.
    client = trainer.logger.experiment
    client.log_artifact(run_id, str(my_onnx_model_path), artifact_path="onnx")
    client.log_metric(run_id, "best_val_balanced_acc", float(my_best_score))

    # Bonus : le modele en " modele MLflow " (model_mlflow/), inscrit au Model Registry :
    # la version du registre pointe vers ce dossier du run, elle n'en fait pas de copie.    with mlflow.start_run(run_id=run_id):                 # rouvre le run cree par Lightning
    with mlflow.start_run(run_id=run_id):                 # rouvre le run cree par Lightning
        mlflow.onnx.log_model(
            onnx.load(my_onnx_model_path),                             # le modele charge, pas son chemin
            artifact_path="model_mlflow",
            registered_model_name="vehicle_classifier",    # l'inscrit aussi au Model Registry (nouvelle version a chaque run)
        )