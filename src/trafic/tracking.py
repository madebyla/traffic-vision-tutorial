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

    # TODO (exercice 2)
    # 1. le meilleur checkpoint et son score, gardes par ModelCheckpoint :
    #    trainer.checkpoint_callback.best_model_path (un texte) et .best_model_score (un tenseur)
    # 2. recharger le modele comme dans scripts/onnx/export.py (#5) : LitClassifier.load_from_checkpoint(..., map_location="cpu"),
    #    puis export_onnx(lit.model, chemin) avec chemin = ONNX_DIR / run_id / "vehicle_classifier.onnx"
    # 3. l'envoyer au run : client = trainer.logger.experiment (un MlflowClient), run_id = trainer.logger.run_id
    #    client.log_artifact(run_id, str(chemin), artifact_path="onnx")
    #    client.log_metric(run_id, "best_val_balanced_acc", float(score))
    # Pieges : le client demande toujours le run_id en premier argument (contrairement a mlflow.log_metric) ;
    # log_artifact veut un chemin en texte ; best_model_score est un tenseur : float(...) pour MLflow ;
    # best_model_path vaut "" si fit s'arrete avant la 1re validation (Ctrl+C, fast_dev_run) : load_from_checkpoint("")
    # plante, prevoir un return ; lire client et run_id une seule fois, en haut, puis reutiliser les variables.
    # Ou regarder : la metrique est dans l'onglet Overview (Metrics), pas dans Artifacts ;
    # best_val_balanced_acc (le checkpoint exporte) != val_balanced_acc (la derniere epoque).
    # Tant que ce n'est pas ecrit, la fonction previent sans planter (a remplacer) :
    print("log_onnx : pas encore ecrit (exercice 2), aucun ONNX envoye a MLflow")
