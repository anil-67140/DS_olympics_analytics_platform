"""Prediction API: uvicorn api.main:app"""

from contextlib import asynccontextmanager
from typing import Literal

from fastapi import FastAPI, Request
from pydantic import BaseModel, Field

from olympics.data import load
from olympics.features import features_for
from olympics.predict import load_model, probability


class Entry(BaseModel):
    ID: int | None = None
    NOC: str = Field(examples=["USA"])
    Sport: str = Field(examples=["Swimming"])
    Event: str = Field(examples=["Swimming Men's 100 metres Freestyle"])
    Sex: Literal["M", "F"]
    Season: Literal["Summer", "Winter"]
    Year: int = Field(ge=1896, le=2016)
    Age: float = Field(ge=10, le=100)
    Height: float = Field(ge=100, le=250)
    Weight: float = Field(ge=25, le=250)
    is_host: Literal[0, 1] = 0
    event_entrants: int = Field(ge=1)
    event_nations: int = Field(ge=1)
    teammates_in_event: int = Field(ge=1)
    noc_games_entries: int = Field(ge=1)


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.history = load()
    app.state.model, app.state.meta = load_model(app.state.history)
    yield


app = FastAPI(title="Olympic medal prediction", lifespan=lifespan)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict")
def predict(entry: Entry, request: Request):
    state = request.app.state
    p = probability(state.model, features_for(state.history, entry.model_dump()))
    return {"probability": round(p, 4), "medal": p >= state.meta["threshold"]}
