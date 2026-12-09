"""Local FastAPI scoring with the 1994 XGBoost research model."""

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")

import hashlib
import io
import json
from functools import lru_cache
from pathlib import Path
from time import perf_counter
from typing import Annotated, Literal
from uuid import uuid4

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, ConfigDict, Field, field_validator

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "models/25_classical_research.joblib"

SYNTHETIC_CLAIM = {
    "Make": "Toyota",
    "AccidentArea": "Urban",
    "VehicleCategory": "Sport",
    "VehiclePrice": "20,000 to 29,000",
    "Deductible": 400,
    "Days:Policy-Accident": "more than 30",
    "Days:Policy-Claim": "more than 30",
    "AgeOfVehicle": "5 years",
    "NumberOfCars": "1 vehicle",
    "BasePolicy": "Collision",
}

class Claim(BaseModel):
    """The ten model inputs in course CSV encodings."""

    model_config = ConfigDict(extra="forbid", json_schema_extra={"example": SYNTHETIC_CLAIM})

    Make: Literal["Accura", "BMW", "Chevrolet", "Dodge", "Ferrari", "Ford", "Honda",
                  "Jaguar", "Lexus", "Mazda", "Mecedes", "Mercury", "Nisson", "Pontiac", "Porche",
                  "Saab", "Saturn", "Toyota", "VW"]
    AccidentArea: Literal["Rural", "Urban"]
    VehicleCategory: Literal["Sedan", "Sport", "Utility"]
    VehiclePrice: Literal["less than 20,000", "20,000 to 29,000", "30,000 to 39,000",
                          "40,000 to 59,000", "60,000 to 69,000", "more than 69,000"]
    Deductible: Annotated[int, Field(strict=True)]
    policy_accident_days: Literal["none", "1 to 7", "8 to 15", "15 to 30", "more than 30"] = Field(
        alias="Days:Policy-Accident"
    )
    policy_claim_days: Literal["none", "8 to 15", "15 to 30", "more than 30"] = Field(
        alias="Days:Policy-Claim"
    )
    AgeOfVehicle: Literal["new", "2 years", "3 years", "4 years", "5 years",
                          "6 years", "7 years", "more than 7"]
    NumberOfCars: Literal["1 vehicle", "2 vehicles", "3 to 4", "5 to 8", "more than 8"]
    BasePolicy: Literal["All Perils", "Collision", "Liability"]

    @field_validator("Deductible")
    @classmethod
    def validate_deductible(cls, value: int) -> int:
        if value not in (300, 400, 500, 700):
            raise ValueError("Use a course deductible: 300, 400, 500 or 700.")
        return value


app = FastAPI(title="FraudLens research inference demo")


@app.middleware("http")
async def log_request(request: Request, call_next):
    request_id = str(uuid4())
    started = perf_counter()
    status = 500
    try:
        response = await call_next(request)
        status = response.status_code
        response.headers["X-Request-ID"] = request_id
        return response
    finally:
        print(json.dumps({
            "event": "http_request",
            "request_id": request_id,
            "method": request.method,
            "route": getattr(request.scope.get("route"), "path", None),
            "status": status,
            "duration_ms": round((perf_counter() - started) * 1000, 3),
            "model_version": getattr(request.state, "model_version", None),
        }), flush=True)


@lru_cache(maxsize=1)
def load_pipeline():
    artifact = MODEL.read_bytes()
    bundle = joblib.load(io.BytesIO(artifact))
    model = bundle["model"]
    features = bundle["features"]
    if (bundle["name"] != "xgboost_regularized"
            or features != list(model.feature_names_in_)
            or set(features) != set(SYNTHETIC_CLAIM)):
        raise ValueError("Unexpected XGBoost model or feature schema")
    return model, features, hashlib.sha256(artifact).hexdigest()


def score_claim(claim: dict, request: Request):
    try:
        pipeline, features, version = load_pipeline()
    except (OSError, ValueError, KeyError) as exc:
        raise HTTPException(
            status_code=503, detail="The local XGBoost research model is unavailable."
        ) from exc

    frame = pd.DataFrame([claim], columns=features)
    fraud_index = list(pipeline.classes_).index(1)
    score = float(pipeline.predict_proba(frame)[0, fraud_index])
    request.state.model_version = version
    return {
        "status": "NOT_DEPLOYABLE",
        "model": "xgboost_regularized",
        "model_version": version,
        "training_year": 1994,
        "model_score": score,
    }


@app.post("/demo/predict")
def predict_example(request: Request):
    """Score the built-in example."""
    return score_claim(SYNTHETIC_CLAIM, request)


@app.post("/demo/score")
def score_submitted_claim(claim: Claim, request: Request):
    """Score a caller-supplied claim."""
    return score_claim(claim.model_dump(by_alias=True), request)


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=8003, access_log=False)
