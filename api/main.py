"""FastAPI-сервис предсказания цены объявления Airbnb."""
import os
import pickle
from contextlib import asynccontextmanager
from typing import Literal

import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

MODEL_PATH = os.getenv("MODEL_PATH", "/models/model.pkl")
state: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    with open(MODEL_PATH, "rb") as f:
        state["model"] = pickle.load(f)
    yield
    state.clear()


app = FastAPI(title="Airbnb price API", version="1.0.0", lifespan=lifespan)


class Listing(BaseModel):
    latitude: float = Field(..., examples=[51.5111])
    longitude: float = Field(..., examples=[-0.19825])
    accommodates: int = Field(..., ge=1, examples=[2])
    bathrooms: float | None = Field(None, ge=0, examples=[1.0])
    bedrooms: float | None = Field(None, ge=0, examples=[1.0])
    beds: float | None = Field(None, ge=0, examples=[1.0])
    minimum_nights: float | None = Field(None, ge=1, examples=[3])
    neighbourhood_cleansed: str = Field(..., examples=["Kensington and Chelsea"])
    property_type: str = Field(..., examples=["Entire rental unit"])
    room_type: Literal["Entire home/apt", "Private room", "Shared room", "Hotel room"] = Field(
        ..., examples=["Entire home/apt"]
    )


class Prediction(BaseModel):
    price: float


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "model_loaded": "model" in state}


@app.post("/predict", response_model=Prediction)
def predict(listing: Listing) -> Prediction:
    model = state.get("model")
    if model is None:
        raise HTTPException(status_code=503, detail="Модель не загружена")
    X = pd.DataFrame([listing.model_dump()])
    # пайплайн обучен на log1p(price) и сам возвращает цену в исходной шкале
    price = float(model.predict(X)[0])
    return Prediction(price=round(price, 2))
