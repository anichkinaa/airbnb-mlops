import numpy as np
import pandas as pd
import pytest

from src.analysis import compare_distributions, describe_predictions, psi, quality_metrics


def test_describe_predictions():
    s = describe_predictions(pd.Series([10.0, 20.0, 30.0, np.nan]))
    assert s["Объектов"] == 3
    assert s["Среднее"] == pytest.approx(20.0)
    assert s["Медиана"] == pytest.approx(20.0)


def test_psi_detects_shift():
    rng = np.random.default_rng(0)
    base = rng.normal(100, 20, 2000)
    assert psi(base, rng.normal(100, 20, 2000)) < 0.1
    assert psi(base, rng.normal(140, 20, 2000)) > 0.25


def test_compare_distributions_keys():
    rng = np.random.default_rng(1)
    res = compare_distributions(rng.normal(100, 10, 500), rng.normal(110, 10, 500))
    assert res["Разница средних"] == pytest.approx(10, abs=2)
    assert res["KS p-value"] < 0.05


def test_quality_metrics_optional():
    df = pd.DataFrame({"price": [100.0, 200.0], "prediction": [110.0, 190.0]})
    assert quality_metrics(df, "price", "prediction")["MAE"] == pytest.approx(10.0)
    assert quality_metrics(df.drop(columns="price"), "price", "prediction") is None
