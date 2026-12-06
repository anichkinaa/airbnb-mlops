"""Загрузка данных из S3 (Yandex Object Storage) и подготовка признаков."""
import io

import boto3
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

from src.config import Settings, settings

NUMERIC_FEATURES = [
    "latitude",
    "longitude",
    "accommodates",
    "bathrooms",
    "bedrooms",
    "beds",
    "minimum_nights",
]
CATEGORICAL_FEATURES = ["neighbourhood_cleansed", "property_type", "room_type"]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES
TARGET = "price"

PRICE_MIN, PRICE_MAX = 10.0, 2000.0  # отсекаем ошибочные и экстремальные цены


def load_from_s3(cfg: Settings = settings) -> pd.DataFrame:
    """Читает CSV из бакета через boto3 (ключи берутся из окружения)."""
    s3 = boto3.client(
        "s3",
        endpoint_url=cfg.s3_endpoint_url,
        region_name=cfg.s3_region,
        aws_access_key_id=cfg.aws_access_key_id,
        aws_secret_access_key=cfg.aws_secret_access_key,
    )
    obj = s3.get_object(Bucket=cfg.s3_bucket, Key=cfg.s3_key)
    return pd.read_csv(io.BytesIO(obj["Body"].read()))


def prepare(df: pd.DataFrame) -> pd.DataFrame:
    """Очистка: валидная цена, разумный minimum_nights, нужные колонки."""
    df = df.dropna(subset=[TARGET])
    df = df[(df[TARGET] >= PRICE_MIN) & (df[TARGET] <= PRICE_MAX)].copy()
    df["minimum_nights"] = df["minimum_nights"].clip(upper=365)
    return df[["listing_id"] + FEATURES + [TARGET]].reset_index(drop=True)


def split(df: pd.DataFrame, test_size: float = 0.2, random_state: int = 42):
    """Train/test split по listing_id: одно объявление встречается в нескольких
    снапшотах, поэтому все его строки попадают в одну часть (без утечки)."""
    gss = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=random_state)
    train_idx, test_idx = next(gss.split(df, groups=df["listing_id"]))
    train, test = df.iloc[train_idx], df.iloc[test_idx]
    return train[FEATURES], test[FEATURES], train[TARGET], test[TARGET]


def regression_metrics(y_true, y_pred) -> dict:
    from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

    return {
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "R2": float(r2_score(y_true, y_pred)),
    }
