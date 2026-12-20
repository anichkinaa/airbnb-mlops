"""Анализ результатов инференса: streamlit run app.py

Загрузите CSV с предсказаниями (колонка prediction) для базовой и новой выборок.
Без загрузки используются заранее подготовленные predictions/baseline.csv и predictions/new.csv
(их создаёт python -m src.predict_batch).
"""
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

from src.analysis import compare_distributions, describe_predictions, psi, quality_metrics

ROOT = Path(__file__).parent
DEFAULTS = {"Базовая": ROOT / "predictions" / "baseline.csv", "Новая": ROOT / "predictions" / "new.csv"}

st.set_page_config(page_title="Airbnb: анализ предсказаний", layout="wide")
st.title("Анализ предсказаний цены Airbnb (Лондон)")


def load(label: str) -> pd.DataFrame | None:
    file = st.sidebar.file_uploader(f"{label} выборка (CSV)", type="csv", key=label)
    if file is not None:
        return pd.read_csv(file)
    if DEFAULTS[label].exists():
        st.sidebar.caption(f"{label}: пример {DEFAULTS[label].relative_to(ROOT)}")
        return pd.read_csv(DEFAULTS[label])
    return None


st.sidebar.header("Данные")
frames = {label: load(label) for label in DEFAULTS}
frames = {k: v for k, v in frames.items() if v is not None}
if not frames:
    st.info("Загрузите хотя бы один CSV с колонкой предсказаний в боковой панели.")
    st.stop()

first = next(iter(frames.values()))
numeric_cols = [c for c in first.columns if pd.api.types.is_numeric_dtype(first[c])]
pred_col = st.sidebar.selectbox(
    "Колонка предсказаний", numeric_cols,
    index=numeric_cols.index("prediction") if "prediction" in numeric_cols else 0,
)
target_col = st.sidebar.selectbox(
    "Колонка истинной цены (если есть)", ["—"] + numeric_cols,
    index=(numeric_cols.index("price") + 1) if "price" in numeric_cols else 0,
)
for label, df in frames.items():
    if pred_col not in df:
        st.error(f"В выборке «{label}» нет колонки {pred_col}")
        st.stop()

data = pd.concat([df.assign(sample=label) for label, df in frames.items()], ignore_index=True)

# --- Статистики ---------------------------------------------------------------
st.header("Статистики предсказаний")
cols = st.columns(len(frames))
for col, (label, df) in zip(cols, frames.items()):
    s = describe_predictions(df[pred_col])
    with col:
        st.subheader(label)
        a, b, c = st.columns(3)
        a.metric("Объектов", f"{s['Объектов']:,}".replace(",", " "))
        b.metric("Средняя цена", f"£{s['Среднее']:.1f}")
        c.metric("Медиана", f"£{s['Медиана']:.1f}")
st.dataframe(
    pd.DataFrame({label: describe_predictions(df[pred_col]) for label, df in frames.items()}).round(2),
    width="stretch",
)

if target_col != "—":
    q = {label: quality_metrics(df, target_col, pred_col) for label, df in frames.items()}
    q = {k: v for k, v in q.items() if v}
    if q:
        st.subheader("Качество (есть истинные цены)")
        st.dataframe(pd.DataFrame(q).round(3), width="stretch")

# --- Визуализации -------------------------------------------------------------
st.header("Распределение предсказаний")
clip = st.slider("Обрезать хвост по квантилю", 0.90, 1.0, 0.99, 0.01)
upper = data[pred_col].quantile(clip)
view = data[data[pred_col] <= upper]

left, right = st.columns(2)
with left:
    fig = px.histogram(view, x=pred_col, color="sample", nbins=60, barmode="overlay",
                       histnorm="probability density", opacity=0.6,
                       labels={pred_col: "Предсказанная цена, £", "sample": "Выборка"})
    st.plotly_chart(fig, width="stretch")
with right:
    fig = px.box(view, x="sample", y=pred_col, color="sample",
                 labels={pred_col: "Предсказанная цена, £", "sample": "Выборка"})
    st.plotly_chart(fig, width="stretch")

group_cols = [c for c in ["room_type", "neighbourhood_cleansed", "property_type"] if c in data]
if group_cols:
    by = st.selectbox("Средняя цена в разрезе", group_cols)
    agg = (data.groupby([by, "sample"])[pred_col].mean().reset_index()
           .sort_values(pred_col, ascending=False))
    top = agg.groupby(by)[pred_col].mean().nlargest(15).index
    fig = px.bar(agg[agg[by].isin(top)], x=by, y=pred_col, color="sample", barmode="group",
                 labels={pred_col: "Средняя предсказанная цена, £", "sample": "Выборка"})
    st.plotly_chart(fig, width="stretch")

if target_col != "—" and target_col in view:
    fig = px.scatter(view.sample(min(len(view), 3000), random_state=0), x=target_col, y=pred_col,
                     color="sample", opacity=0.4,
                     labels={target_col: "Истинная цена, £", pred_col: "Предсказание, £"})
    lim = float(upper)
    fig.add_shape(type="line", x0=0, y0=0, x1=lim, y1=lim, line=dict(dash="dash", color="grey"))
    st.plotly_chart(fig, width="stretch")

# --- Сравнение выборок --------------------------------------------------------
st.header("Сравнение базовой и новой выборок")
if len(frames) < 2:
    st.info("Загрузите вторую выборку для сравнения.")
else:
    base, new = frames["Базовая"][pred_col], frames["Новая"][pred_col]
    cmp = compare_distributions(base, new)
    a, b, c, d = st.columns(4)
    a.metric("Δ средней", f"£{cmp['Разница средних']:+.1f}", f"{cmp['Разница средних, %']:+.1f}%")
    b.metric("KS-статистика", f"{cmp['KS-статистика']:.3f}")
    c.metric("KS p-value", f"{cmp['KS p-value']:.3g}")
    d.metric("PSI", f"{cmp['PSI']:.3f}")
    value = psi(base, new)
    verdict = ("сдвига нет" if value < 0.1 else "умеренный сдвиг" if value < 0.25
               else "значительный сдвиг")
    st.write(f"По PSI: **{verdict}** (порог 0.1 / 0.25). "
             f"KS-тест {'отвергает' if cmp['KS p-value'] < 0.05 else 'не отвергает'} "
             "гипотезу об одинаковом распределении на уровне 0.05.")
    quant = pd.DataFrame({
        "Базовая": base.quantile([0.1, 0.25, 0.5, 0.75, 0.9]),
        "Новая": new.quantile([0.1, 0.25, 0.5, 0.75, 0.9]),
    })
    quant["Разница"] = quant["Новая"] - quant["Базовая"]
    quant.index = [f"P{int(q * 100)}" for q in quant.index]
    st.dataframe(quant.round(2), width="stretch")
