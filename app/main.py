from contextlib import asynccontextmanager
from pathlib import Path
from sysconfig import get_path
from typing import AsyncGenerator

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from sklearn.pipeline import Pipeline

from app.models import WineSample

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_FILENAME = "linear_regression_wine_quality.pkl"
MODEL_PATHS = (
    PROJECT_ROOT / "models" / MODEL_FILENAME,
    Path(get_path("data")) / "models" / MODEL_FILENAME,
    Path(get_path("purelib")) / MODEL_FILENAME,
)
STATIC_PATH = Path(__file__).resolve().parent / "static"
FEATURE_NAMES = (
    "wine_type",
    "alcohol",
    "citric_acid",
    "density",
    "ph",
    "residual_sugar",
    "total_sulfur_dioxide",
    "fixed_acidity",
)


def load_model() -> Pipeline:
    model_path = next((path for path in MODEL_PATHS if path.is_file()), None)
    if model_path is None:
        searched_paths = ", ".join(str(path) for path in MODEL_PATHS)
        raise FileNotFoundError(f"Trained model not found. Searched: {searched_paths}")

    model = joblib.load(model_path)
    model_features = tuple(getattr(model, "feature_names_in_", ()))
    if model_features != FEATURE_NAMES:
        raise ValueError(
            "The trained model input features do not match the prediction API. "
            f"Expected {FEATURE_NAMES}, got {model_features}."
        )
    return model


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    app.state.model = load_model()
    yield


app = FastAPI(
    title="Wine Quality Predictor",
    description="Estimate wine quality from production sensor measurements.",
    version="1.0.0",
    lifespan=lifespan,
)
app.mount("/static", StaticFiles(directory=STATIC_PATH), name="static")


@app.get("/", include_in_schema=False)
def read_root() -> FileResponse:
    return FileResponse(STATIC_PATH / "index.html")


@app.get("/api/health")
def health(request: Request) -> dict[str, str]:
    if getattr(request.app.state, "model", None) is None:
        raise HTTPException(status_code=503, detail="Prediction model is not ready.")

    return {
        "status": "ok",
        "model": "ready",
    }


@app.post("/api/predict")
@app.post("/predict/", include_in_schema=False)
def predict(sample: WineSample, request: Request) -> dict[str, float]:
    model = getattr(request.app.state, "model", None)
    if model is None:
        raise HTTPException(status_code=503, detail="Prediction model is not ready.")

    input_data = pd.DataFrame(
        [sample.model_dump()],
        columns=FEATURE_NAMES,
    )
    prediction = float(model.predict(input_data)[0])
    return {"quality_score": prediction}
