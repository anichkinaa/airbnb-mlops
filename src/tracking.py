"""Обучение Pipeline с логированием в MLflow (локально, без сервера).

Используется в notebooks/03_mlflow.ipynb.
"""
import warnings
from pathlib import Path

import mlflow
import mlflow.sklearn
from mlflow.models import infer_signature

from src.data import regression_metrics
from src.pipeline import DEFAULT_MODEL_PARAMS, build_pipeline

EXPERIMENT_NAME = "airbnb-price"
# MLflow сохраняет sklearn-модели через skops; эти типы из нашего же Pipeline
# нужно явно разрешить, чтобы модель можно было загрузить обратно.
SKOPS_TRUSTED_TYPES = [
    "numpy.dtype",
    "sklearn.ensemble._hist_gradient_boosting.predictor.TreePredictor",
]


def setup_mlflow(root: Path, experiment: str = EXPERIMENT_NAME) -> str:
    """Локальное хранилище: метаданные в mlflow.db, артефакты в mlruns/."""
    mlflow.set_tracking_uri(f"sqlite:///{(root / 'mlflow.db').as_posix()}")
    if mlflow.get_experiment_by_name(experiment) is None:
        mlflow.create_experiment(experiment, artifact_location=(root / "mlruns").as_uri())
    mlflow.set_experiment(experiment)
    return experiment


def train_and_log(run_name, X_train, X_test, y_train, y_test, random_state=42, **model_params):
    """Обучает Pipeline, логирует гиперпараметры, метрики на test и модель.

    Возвращает (run_id, pipeline, metrics).
    """
    params = {**DEFAULT_MODEL_PARAMS, **model_params}
    with mlflow.start_run(run_name=run_name) as run:
        mlflow.log_params({**params, "random_state": random_state,
                           "n_train": len(X_train), "n_test": len(X_test)})
        pipe = build_pipeline(random_state=random_state, **params)
        pipe.fit(X_train, y_train)
        y_pred = pipe.predict(X_test)
        metrics = regression_metrics(y_test, y_pred)
        mlflow.log_metrics({f"test_{k}": v for k, v in metrics.items()})
        with warnings.catch_warnings():  # подсказка MLflow про int-колонки нам не нужна
            warnings.simplefilter("ignore", UserWarning)
            signature = infer_signature(X_test.head(100), y_pred[:100])
        mlflow.sklearn.log_model(
            pipe,
            name="model",
            signature=signature,
            input_example=X_test.head(3),
            skops_trusted_types=SKOPS_TRUSTED_TYPES,
        )
    return run.info.run_id, pipe, metrics
