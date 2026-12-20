"""Общие фикстуры: небольшой синтетический набор в формате prepared/listings.csv."""
import os

import numpy as np
import pandas as pd
import pytest

from src.data import prepare, split
from src.pipeline import build_pipeline

os.environ.setdefault("MLFLOW_DISABLE_TELEMETRY", "true")  # без сетевых запросов

NEIGHBOURHOODS = ["Westminster", "Camden", "Hackney", "Kensington and Chelsea"]
PROPERTY_TYPES = ["Entire rental unit", "Private room in home", "Entire condo"]
ROOM_TYPES = ["Entire home/apt", "Private room", "Shared room", "Hotel room"]


def make_raw(n: int = 240, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    accommodates = rng.integers(1, 7, n)
    df = pd.DataFrame({
        "listing_id": rng.integers(1, n // 2, n),
        "snapshot_date": rng.choice(["2025-06-01", "2025-09-01"], n),
        "latitude": rng.uniform(51.4, 51.6, n),
        "longitude": rng.uniform(-0.3, 0.1, n),
        "accommodates": accommodates,
        "bathrooms": rng.choice([1.0, 1.5, 2.0, np.nan], n),
        "bedrooms": rng.choice([1.0, 2.0, 3.0, np.nan], n),
        "beds": rng.choice([1.0, 2.0, np.nan], n),
        "minimum_nights": rng.choice([1.0, 2.0, 30.0, 1000.0, np.nan], n),
        "neighbourhood_cleansed": rng.choice(NEIGHBOURHOODS, n),
        "property_type": rng.choice(PROPERTY_TYPES, n),
        "room_type": rng.choice(ROOM_TYPES, n),
        "price": np.clip(40 * accommodates + rng.normal(0, 15, n), 15, None),
    })
    # несколько невалидных цен, которые prepare() должен отбросить
    df.loc[:4, "price"] = [np.nan, 0.0, 5.0, 5000.0, 9999.0]
    return df


@pytest.fixture
def raw_df() -> pd.DataFrame:
    return make_raw()


@pytest.fixture
def splits(raw_df):
    return split(prepare(raw_df))


@pytest.fixture
def fitted_pipeline(splits):
    X_train, _, y_train, _ = splits
    pipe = build_pipeline(max_iter=20)  # быстрое обучение на маленьких данных
    return pipe.fit(X_train, y_train)
