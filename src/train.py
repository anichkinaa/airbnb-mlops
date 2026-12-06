"""Batch-обучение: S3 -> split -> fit pipeline -> метрики -> pickle в MODEL_PATH.

Запуск: python -m src.train
"""
import json
import logging
import pickle
import sys
from pathlib import Path

from src.config import settings
from src.data import load_from_s3, prepare, regression_metrics, split
from src.pipeline import build_pipeline

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("train")


def main() -> int:
    log.info("Читаю s3://%s/%s (%s)", settings.s3_bucket, settings.s3_key, settings.s3_endpoint_url)
    df = prepare(load_from_s3(settings))
    X_train, X_test, y_train, y_test = split(df)
    log.info("train=%d, test=%d", len(X_train), len(X_test))

    pipe = build_pipeline()
    pipe.fit(X_train, y_train)

    metrics = regression_metrics(y_test, pipe.predict(X_test))
    log.info("Метрики на test: %s", json.dumps({k: round(v, 3) for k, v in metrics.items()}))

    path = Path(settings.model_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(pipe, f)
    path.with_name("metrics.json").write_text(json.dumps(metrics, indent=2))
    log.info("Модель сохранена в %s", path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
