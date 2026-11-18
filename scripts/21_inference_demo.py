"""Local FastAPI demonstration of the frozen research pipeline on a synthetic claim."""

import hashlib
import io
import json
from functools import lru_cache
from pathlib import Path
from typing import Annotated, Literal

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field, field_validator

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "models/08_selected_1994_trained_model.joblib"
SIGNOFF = ROOT / "docs/09_pretest_integrity.json"

SYNTHETIC_CLAIM = {
    "WeekOfMonth": 2,
    "DayOfWeek": "Monday",
    "Make": "Toyota",
    "AccidentArea": "Urban",
    "DayOfWeekClaimed": "Wednesday",
    "MonthClaimed": "Apr",
    "WeekOfMonthClaimed": 2,
    "VehicleCategory": "Sport",
    "VehiclePrice": "20,000 to 29,000",
    "Deductible": 400,
    "Days:Policy-Accident": "more than 30",
    "Days:Policy-Claim": "more than 30",
    "AgeOfVehicle": "5 years",
    "NumberOfCars": "1 vehicle",
    "BasePolicy": "Collision",
}

Week = Annotated[int, Field(strict=True, ge=1, le=5)]
Weekday = Literal["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]


class SyntheticClaim(BaseModel):
    """Course CSV encodings for the frozen model's 15 features."""

    model_config = ConfigDict(extra="forbid", json_schema_extra={"example": SYNTHETIC_CLAIM})

    WeekOfMonth: Week
    DayOfWeek: Weekday
    Make: Literal["Accura", "BMW", "Chevrolet", "Dodge", "Ford", "Honda", "Jaguar",
                  "Mazda", "Mecedes", "Mercury", "Nisson", "Pontiac", "Porche",
                  "Saab", "Saturn", "Toyota", "VW"]
    AccidentArea: Literal["Rural", "Urban"]
    DayOfWeekClaimed: Weekday | Literal["0"]
    MonthClaimed: Literal["0", "Jan", "Feb", "Mar", "Apr", "May", "Jun",
                          "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    WeekOfMonthClaimed: Week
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


@lru_cache(maxsize=1)
def load_frozen_pipeline():
    signoff = json.loads(SIGNOFF.read_text())
    artifact = MODEL.read_bytes()
    if hashlib.sha256(artifact).hexdigest() != signoff["frozen_model_file_sha256"]:
        raise ValueError("Unexpected model fingerprint")
    pipeline = joblib.load(io.BytesIO(artifact))
    if list(pipeline.feature_names_in_) != signoff["features"]:
        raise ValueError("Pipeline feature schema differs from sign-off")
    return pipeline, signoff


def score_claim(claim: dict):
    try:
        pipeline, signoff = load_frozen_pipeline()
    except (OSError, ValueError) as exc:
        raise HTTPException(
            status_code=503, detail="The frozen local research model is unavailable."
        ) from exc

    if set(claim) != set(signoff["features"]):
        raise HTTPException(status_code=503, detail="The demo schema differs from sign-off.")
    frame = pd.DataFrame([claim], columns=signoff["features"])
    fraud_index = list(pipeline.classes_).index(1)
    return {
        "status": "NOT_DEPLOYABLE",
        "synthetic_claim": claim,
        "model": signoff["selected_model"],
        "training_year": signoff["training_year"],
        "model_score": float(pipeline.predict_proba(frame)[0, fraud_index]),
    }


@app.post("/demo/predict")
def predict_synthetic_claim():
    """Run the signed-off pipeline on the built-in synthetic example."""
    return score_claim(SYNTHETIC_CLAIM)


@app.post("/demo/score")
def score_synthetic_claim(claim: SyntheticClaim):
    """Score a caller-supplied synthetic claim for the academic demo."""
    return score_claim(claim.model_dump(by_alias=True))


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=8003)
