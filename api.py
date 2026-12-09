"""Optional FastAPI bonus: uvicorn api:app --host 127.0.0.1 --port 8000."""

from contextlib import asynccontextmanager
import os
from typing import Any

from fastapi import FastAPI
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, field_validator

from digits_model import DEFAULT_MODEL, load_model, predict_pixels, validate_pixels


class PredictionInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    pixels: list[list[Any]]

    @field_validator("pixels", mode="before")
    @classmethod
    def validate_matrix(cls, value):
        validate_pixels(value)
        return value


class PredictionOutput(BaseModel):
    predicted_digit: int
    probabilities: dict[str, float]


def create_app(model_path=None):
    @asynccontextmanager
    async def lifespan(application):
        application.state.model = load_model(
            model_path or os.environ.get("DIGITS_MODEL_PATH", DEFAULT_MODEL)
        )
        yield

    application = FastAPI(title="Handwritten Digit Recognition", version="1.0.0", lifespan=lifespan)

    @application.exception_handler(RequestValidationError)
    async def validation_error(request, exc):
        # Do not echo NaN/Infinity from invalid JSON inputs into a JSON response.
        return JSONResponse(status_code=422, content={"detail": [
            {key: error[key] for key in ("loc", "msg", "type")} for error in exc.errors()
        ]})

    @application.get("/health")
    def health():
        return {"status": "ok", "model_loaded": True}

    @application.post("/predict", response_model=PredictionOutput)
    def predict(request: PredictionInput):
        return predict_pixels(application.state.model, request.pixels)

    return application


app = create_app()
