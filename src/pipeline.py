"""Единый sklearn-пайплайн: предобработка + модель.

Модель обёрнута в TransformedTargetRegressor: обучение идёт на log1p(price),
а predict сразу возвращает цену в исходной шкале (expm1).
"""
import numpy as np
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.data import CATEGORICAL_FEATURES, NUMERIC_FEATURES


def build_preprocessor() -> ColumnTransformer:
    numeric = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="constant", fill_value="missing")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    return ColumnTransformer(
        [
            ("num", numeric, NUMERIC_FEATURES),
            ("cat", categorical, CATEGORICAL_FEATURES),
        ]
    )


DEFAULT_MODEL_PARAMS = {"max_iter": 500, "learning_rate": 0.05}


def build_pipeline(random_state: int = 42, **model_params) -> Pipeline:
    """model_params переопределяют гиперпараметры HistGradientBoostingRegressor
    (по умолчанию DEFAULT_MODEL_PARAMS, как в ДЗ1)."""
    params = {**DEFAULT_MODEL_PARAMS, **model_params}
    regressor = TransformedTargetRegressor(
        regressor=HistGradientBoostingRegressor(random_state=random_state, **params),
        func=np.log1p,
        inverse_func=np.expm1,
    )
    return Pipeline([("preprocess", build_preprocessor()), ("model", regressor)])
