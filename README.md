# Airbnb MLOps

Проект ML/DLOps (ДЗ1 + ДЗ2). Данные: Inside Airbnb (Лондон).

![tests](https://github.com/anichkinaa/airbnb-mlops/actions/workflows/tests.yml/badge.svg)

## Задача

Регрессия: предсказать цену за ночь.

## Данные

`s3://mlops26-course-bucket/prepared/listings.csv` 

| Колонка | Тип | Использование |
|---|---|---|
| `listing_id` | int | группа для train/test split (не признак) |
| `snapshot_date` | str | не используется |
| `latitude`, `longitude` | float | числовой признак |
| `accommodates` | int | числовой признак |
| `bathrooms`, `bedrooms`, `beds` | float, есть пропуски | числовой признак |
| `minimum_nights` | float, есть пропуски | числовой признак (обрезан до 365) |
| `neighbourhood_cleansed` | str, 33 значения | категориальный признак |
| `property_type` | str, 57 значений | категориальный признак |
| `room_type` | str, 4 значения | категориальный признак |
| `price` | float | целевая (оставлены цены 10–2000) |



## Модель и метрики

Пайплайн: числовые признаки: `SimpleImputer(median)` + `StandardScaler`, категориальные: `SimpleImputer(constant)` + `OneHotEncoder(handle_unknown="ignore")`, модель:  `HistGradientBoostingRegressor` внутри `TransformedTargetRegressor(log1p / expm1)`.

| Метрика  | Модель | Бейзлайн  |
|---|---|---|
| MAE | 64.47 | 119.82 |
| RMSE | 118.21 | 191.01 |
| R2 | 0.597 | -0.052 |

## Структура

```
src/            config, data (S3 + подготовка), pipeline, train (ДЗ1)
                tracking (MLflow), predict_batch (CSV для Streamlit), analysis (статистики) — ДЗ2
api/main.py     FastAPI: POST /predict
notebooks/      01_training, 02_pipeline (ДЗ1), 03_mlflow (ДЗ2)
tests/          pytest: данные, Pipeline, сохранение/загрузка, API, MLflow, статистики
predictions/    готовые CSV с предсказаниями (базовая и новая выборки) для Streamlit
app.py          Streamlit-приложение анализа предсказаний
.github/workflows/tests.yml   CI: pytest на push и pull_request
```

## Настройка S3

Скопировать `.env.example` в `.env` и вписать ключи. `.env` в `.gitignore` и `.dockerignore`.

| Переменная | Значение по умолчанию |
|---|---|
| `S3_ENDPOINT_URL` | `https://storage.yandexcloud.net` |
| `AWS_DEFAULT_REGION` | `ru-central1` |
| `S3_BUCKET` | `mlops26-course-bucket` |
| `S3_KEY` | `prepared/listings.csv` |
| `AWS_ACCESS_KEY_ID` | — |
| `AWS_SECRET_ACCESS_KEY` | — |
| `MODEL_PATH` | `/models/model.pkl` |

## Локальный запуск

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
copy .env.example .env   # и заполнить ключи
jupyter nbconvert --to notebook --execute --inplace notebooks/01_training.ipynb
jupyter nbconvert --to notebook --execute --inplace notebooks/02_pipeline.ipynb

# обучение и API без Docker
$env:MODEL_PATH="models/model.pkl"
python -m src.train
uvicorn api.main:app --port 8000
```

## Запуск в Docker Compose

```powershell
docker compose up --build
```


Проверка состояния: `GET http://localhost:8000/health` → `{"status": "ok", "model_loaded": true}`.

## ДЗ2: MLflow, тесты, CI, Streamlit

Зависимости ДЗ2 (поверх `requirements.txt`, Docker-образы их не ставят):

```powershell
pip install -r requirements-dev.txt
```

### MLflow

`notebooks/03_mlflow.ipynb`: три запуска Pipeline с разными гиперпараметрами `HistGradientBoostingRegressor`. В каждом запуске логируются гиперпараметры, метрики на test (MAE, RMSE, R2) и обученный Pipeline как артефакт `model`. Сравнение выводится через `mlflow.search_runs()`, лучшая модель загружается из артефакта. Сервер не нужен: метаданные в `mlflow.db`, артефакты в `mlruns/` (оба в `.gitignore`).

```powershell
jupyter nbconvert --to notebook --execute --inplace notebooks/03_mlflow.ipynb
mlflow ui --backend-store-uri sqlite:///mlflow.db   # по желанию
```

### Тесты

```powershell
pytest
```

Тесты работают на маленьком синтетическом наборе (`tests/conftest.py`): без S3 (boto3 подменён mock-объектом), без полного обучения и без Docker. Покрыто: чтение из S3 и подготовка данных, split без утечки по `listing_id`, преобразования ColumnTransformer и число предсказаний, pickle-сохранение/загрузка с совпадением предсказаний, `POST /predict` и `/health` через FastAPI `TestClient`, логирование в MLflow, статистики для Streamlit.

### CI

`.github/workflows/tests.yml` запускается на `push` и `pull_request`: Python 3.11, `pip install -r requirements-dev.txt`, `pytest`. Секреты S3 и Docker не нужны. Запуски: вкладка Actions репозитория.

### Streamlit

```powershell
streamlit run app.py
```

В боковой панели загружаются два CSV с колонкой `prediction` (базовая и новая выборки). Без загрузки берутся готовые `predictions/baseline.csv` и `predictions/new.csv`: предсказания модели для самого раннего и самого позднего снапшота Inside Airbnb (по 3000 объявлений). Пересоздать их: `python -m src.predict_batch` (нужны `models/model.pkl` и ключи S3).

Что показывает приложение: число объектов, среднее, медиана, квантили предсказаний; MAE/RMSE/R2, если в CSV есть истинная `price`; гистограмма и box plot распределений, средняя цена по типу жилья или району, истинная цена против предсказания; сравнение выборок: разница средних, KS-тест, PSI и разница квантилей.
