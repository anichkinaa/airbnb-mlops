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
notebooks/01_training.ipynb  обучение с ручными преобразованиями и метрики на test
requirements.txt           зависимости (версии зафиксированы)
requirements-dev.txt       + Jupyter для ноутбуков
```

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
```
