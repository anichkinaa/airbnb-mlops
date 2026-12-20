import pickle

import numpy as np

from src.data import CATEGORICAL_FEATURES, NUMERIC_FEATURES
from src.pipeline import build_preprocessor


def test_preprocessor_output(splits):
    X_train, X_test, _, _ = splits
    pre = build_preprocessor().fit(X_train)
    Xt = pre.transform(X_test)
    n_categories = sum(X_train[c].nunique() for c in CATEGORICAL_FEATURES)
    assert Xt.shape == (len(X_test), len(NUMERIC_FEATURES) + n_categories)
    assert not np.isnan(Xt).any()  # пропуски заполнены


def test_preprocessor_handles_unknown_category(splits):
    X_train, X_test, _, _ = splits
    pre = build_preprocessor().fit(X_train)
    X_new = X_test.head(1).copy()
    X_new["property_type"] = "Castle"
    assert pre.transform(X_new).shape[0] == 1


def test_pipeline_prediction_count(fitted_pipeline, splits):
    _, X_test, _, _ = splits
    preds = fitted_pipeline.predict(X_test)
    assert preds.shape == (len(X_test),)
    assert np.isfinite(preds).all()
    assert (preds > 0).all()  # expm1 от log-цены


def test_pipeline_save_load_same_predictions(fitted_pipeline, splits, tmp_path):
    _, X_test, _, _ = splits
    path = tmp_path / "model.pkl"
    with open(path, "wb") as f:
        pickle.dump(fitted_pipeline, f)
    with open(path, "rb") as f:
        loaded = pickle.load(f)
    np.testing.assert_allclose(loaded.predict(X_test), fitted_pipeline.predict(X_test))
