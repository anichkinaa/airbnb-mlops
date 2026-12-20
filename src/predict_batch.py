"""Готовит CSV с предсказаниями для Streamlit-приложения.

Базовая выборка — самый ранний снапшот Inside Airbnb, новая — самый поздний
(если снапшот один, данные делятся пополам случайно).
В CSV: признаки, истинная цена (price) и предсказание (prediction).

Запуск: python -m src.predict_batch   (нужна модель models/model.pkl и ключи S3)
"""
import logging
import os
import pickle
import sys
from pathlib import Path

import pandas as pd

from src.config import settings
from src.data import FEATURES, TARGET, load_from_s3, prepare

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("predict_batch")


def split_baseline_new(raw: pd.DataFrame, random_state: int = 42):
    dates = sorted(raw["snapshot_date"].dropna().unique()) if "snapshot_date" in raw else []
    if len(dates) >= 2:
        log.info("baseline=%s, new=%s", dates[0], dates[-1])
        return raw[raw["snapshot_date"] == dates[0]], raw[raw["snapshot_date"] == dates[-1]]
    shuffled = raw.sample(frac=1.0, random_state=random_state)
    half = len(shuffled) // 2
    return shuffled.iloc[:half], shuffled.iloc[half:]


def predict_frame(model, df: pd.DataFrame) -> pd.DataFrame:
    out = df[FEATURES + [TARGET]].copy()
    out["prediction"] = model.predict(df[FEATURES]).round(2)
    return out


def main(out_dir: str = "predictions", sample: int = 3000) -> int:
    model_path = Path(os.getenv("MODEL_PATH", "models/model.pkl"))
    with open(model_path, "rb") as f:
        model = pickle.load(f)
    raw = load_from_s3(settings)
    base_raw, new_raw = split_baseline_new(raw)
    out = Path(out_dir)
    out.mkdir(exist_ok=True)
    for name, part in [("baseline", base_raw), ("new", new_raw)]:
        part = prepare(part)
        if len(part) > sample:
            part = part.sample(sample, random_state=42)
        path = out / f"{name}.csv"
        predict_frame(model, part).to_csv(path, index=False)
        log.info("%s: %d строк -> %s", name, len(part), path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
