"""Статистики для сравнения распределений предсказаний (используются в app.py)."""
import numpy as np
import pandas as pd
from scipy import stats

from src.data import regression_metrics


def describe_predictions(pred: pd.Series) -> dict:
    pred = pd.Series(pred).dropna()
    return {
        "Объектов": int(len(pred)),
        "Среднее": float(pred.mean()),
        "Медиана": float(pred.median()),
        "Ст. откл.": float(pred.std()),
        "Мин": float(pred.min()),
        "P05": float(pred.quantile(0.05)),
        "P95": float(pred.quantile(0.95)),
        "Макс": float(pred.max()),
    }


def psi(base, new, bins: int = 10) -> float:
    """Population Stability Index по квантильным бинам базовой выборки.
    < 0.1 — сдвига нет, 0.1–0.25 — умеренный, > 0.25 — значительный."""
    base, new = np.asarray(base, float), np.asarray(new, float)
    edges = np.unique(np.quantile(base, np.linspace(0, 1, bins + 1)))
    edges[0], edges[-1] = -np.inf, np.inf
    b = np.histogram(base, edges)[0] / len(base)
    n = np.histogram(new, edges)[0] / len(new)
    b, n = np.clip(b, 1e-6, None), np.clip(n, 1e-6, None)
    return float(np.sum((n - b) * np.log(n / b)))


def compare_distributions(base, new) -> dict:
    base, new = pd.Series(base).dropna(), pd.Series(new).dropna()
    ks = stats.ks_2samp(base, new)
    return {
        "Разница средних": float(new.mean() - base.mean()),
        "Разница средних, %": float((new.mean() / base.mean() - 1) * 100),
        "KS-статистика": float(ks.statistic),
        "KS p-value": float(ks.pvalue),
        "PSI": psi(base, new),
    }


def quality_metrics(df: pd.DataFrame, target: str, pred: str) -> dict | None:
    """Метрики качества, если в CSV есть истинная цена."""
    if target not in df:
        return None
    sub = df[[target, pred]].dropna()
    return regression_metrics(sub[target], sub[pred]) if len(sub) else None
