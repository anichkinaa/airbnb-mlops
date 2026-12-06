"""Настройки из переменных окружения (локально подхватываются из .env)."""
import os
from dataclasses import dataclass

from dotenv import load_dotenv

load_dotenv()  # не перезаписывает уже заданные переменные окружения


@dataclass(frozen=True)
class Settings:
    s3_endpoint_url: str = os.getenv("S3_ENDPOINT_URL", "https://storage.yandexcloud.net")
    s3_region: str = os.getenv("AWS_DEFAULT_REGION", "ru-central1")
    s3_bucket: str = os.getenv("S3_BUCKET", "mlops26-course-bucket")
    s3_key: str = os.getenv("S3_KEY", "prepared/listings.csv")
    aws_access_key_id: str | None = os.getenv("AWS_ACCESS_KEY_ID")
    aws_secret_access_key: str | None = os.getenv("AWS_SECRET_ACCESS_KEY")
    model_path: str = os.getenv("MODEL_PATH", "/models/model.pkl")


settings = Settings()
