# Airbnb MLOps

Проект ML/DLOps (ДЗ1). Данные: Inside Airbnb (Лондон).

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
pip install -r requirements-dev.txt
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
