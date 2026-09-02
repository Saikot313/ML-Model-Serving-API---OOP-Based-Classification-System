"""
main.py
-------
FastAPI REST API exposing the BreastCancerRiskModel.

Endpoints:
    GET  /health          -> liveness check
    POST /train           -> train (or retrain) the model
    GET  /metadata         -> feature schema + metrics
    POST /predict          -> run a prediction
    GET  /history           -> recent prediction log
"""

import os

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from app.database import PredictionLogger
from app.model import BreastCancerRiskModel, InvalidInputError

MODEL_DIR = "models"

app = FastAPI(
    title="ML Model Serving API",
    description="OOP-designed REST API serving a scikit-learn classifier.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

model = BreastCancerRiskModel()
logger = PredictionLogger()


class PredictRequest(BaseModel):
    features: dict[str, float] = Field(
        ..., description="Mapping of feature name -> numeric value"
    )


class PredictResponse(BaseModel):
    predicted_class: str
    confidence: float


@app.on_event("startup")
def startup_event() -> None:
    """Load a previously saved model if it exists, otherwise leave untrained."""
    if os.path.exists(os.path.join(MODEL_DIR, BreastCancerRiskModel.MODEL_FILENAME)):
        global model
        model = BreastCancerRiskModel.load(MODEL_DIR)


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "trained": model.metadata.trained}


@app.post("/train")
def train() -> dict:
    metadata = model.train()
    model.save(MODEL_DIR)
    return {"message": "Model trained successfully", "metrics": metadata.metrics}


@app.get("/metadata")
def metadata() -> dict:
    if not model.metadata.trained:
        raise HTTPException(status_code=400, detail="Model not trained yet. Call /train first.")
    return {
        "feature_names": model.metadata.feature_names,
        "target_names": model.metadata.target_names,
        "metrics": model.metadata.metrics,
    }


@app.post("/predict", response_model=PredictResponse)
def predict(request: PredictRequest) -> PredictResponse:
    if not model.metadata.trained:
        raise HTTPException(status_code=400, detail="Model not trained yet. Call /train first.")
    try:
        result = model.predict(request.features)
    except InvalidInputError as e:
        raise HTTPException(status_code=422, detail=str(e))

    logger.log(result["predicted_class"], result["confidence"])
    return PredictResponse(**result)


@app.get("/history")
def history(limit: int = 10) -> list[dict]:
    return logger.recent(limit)


# Serve the Tailwind + JS frontend
app.mount("/", StaticFiles(directory="static", html=True), name="static")
