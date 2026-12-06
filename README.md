# Airbnb MLOps — предсказание цены объявления

Курсовой проект ML/DLOps (ДЗ1). Данные: Inside Airbnb (Лондон), подготовленный CSV в Yandex Object Storage.

## Задача

Регрессия: предсказать цену за ночь (`price`) по характеристикам объявления.
Модель обучается на `log1p(price)`, предсказания и метрики — в исходной шкале цены.

## Данные

`s3://mlops26-course-bucket/prepared/listings.csv` — 20 151 строка, 13 колонок, 3 снапшота (2026-03, 06, 09), 8 986 уникальных объявлений.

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

Train/test делится по `listing_id` (`GroupShuffleSplit`, 80/20), чтобы одно объявление из разных снапшотов не попадало в обе части.

## Структура

```
src/config.py              настройки из переменных окружения
src/data.py                загрузка из S3 (boto3), очистка, split, метрики
src/pipeline.py            build_pipeline: ColumnTransformer + HistGradientBoosting (log1p цены)
src/train.py               batch-обучение: S3 -> fit -> метрики -> pickle в MODEL_PATH
api/main.py                FastAPI: GET /health, POST /predict
notebooks/01_training.ipynb  обучение с ручными преобразованиями и метрики на test
notebooks/02_pipeline.ipynb  Pipeline + ColumnTransformer, сохранение и загрузка model.pkl
Dockerfile.train           образ обучения
Dockerfile.api             образ API
compose.yaml               train -> api через общий том models
requirements.txt           зависимости (версии зафиксированы)
requirements-dev.txt       + Jupyter для ноутбуков
```

## Модель и метрики

Пайплайн: числовые признаки — `SimpleImputer(median)` + `StandardScaler`, категориальные — `SimpleImputer(constant)` + `OneHotEncoder(handle_unknown="ignore")`, модель — `HistGradientBoostingRegressor` внутри `TransformedTargetRegressor(log1p / expm1)`, поэтому `predict` сразу возвращает цену.

| Метрика (test, 4 023 строки) | Модель | Бейзлайн (медиана train) |
|---|---|---|
| MAE | 64.47 | 119.82 |
| RMSE | 118.21 | 191.01 |
| R2 | 0.597 | -0.052 |

## Настройка S3

Скопируйте `.env.example` в `.env` и впишите ключи. `.env` в `.gitignore` и `.dockerignore`, ключи нигде в коде не хранятся.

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

Сначала запускается `train`: читает данные из S3 (ключи из `.env` через `env_file`), обучает пайплайн и пишет `/models/model.pkl` в том `models`, затем завершается с кодом 0. После этого стартует `api` (`depends_on: condition: service_completed_successfully`), загружает модель из того же тома и слушает порт 8000. Документация Swagger: http://localhost:8000/docs.

## Пример запроса к /predict

curl:

```bash
curl -X POST http://localhost:8000/predict   -H "Content-Type: application/json"   -d '{"latitude": 51.5111, "longitude": -0.19825, "accommodates": 2, "bathrooms": 1.0, "bedrooms": 1.0, "beds": 1.0, "minimum_nights": 3, "neighbourhood_cleansed": "Kensington and Chelsea", "property_type": "Entire rental unit", "room_type": "Entire home/apt"}'
```

PowerShell:

```powershell
$body = @{
  latitude = 51.5111; longitude = -0.19825; accommodates = 2
  bathrooms = 1.0; bedrooms = 1.0; beds = 1.0; minimum_nights = 3
  neighbourhood_cleansed = "Kensington and Chelsea"
  property_type = "Entire rental unit"; room_type = "Entire home/apt"
} | ConvertTo-Json
Invoke-RestMethod -Method Post -Uri http://localhost:8000/predict -ContentType "application/json" -Body $body
```

Ответ:

```json
{"price": 210.1}
```

`bathrooms`, `bedrooms`, `beds`, `minimum_nights` можно не передавать (заполнятся медианой); неизвестные районы и типы жилья обрабатываются (`handle_unknown="ignore"`). `room_type` — одно из `Entire home/apt`, `Private room`, `Shared room`, `Hotel room`.

Проверка состояния: `GET http://localhost:8000/health` → `{"status": "ok", "model_loaded": true}`.
