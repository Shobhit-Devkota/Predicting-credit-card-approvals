"""
FastAPI backend for the Credit Card Approval System.

Run from the PROJECT ROOT folder:
    uvicorn backend.main:app --reload

Then open:
    http://127.0.0.1:8000/docs      -> try the API in the browser (Swagger UI)
    http://127.0.0.1:8000/app/      -> the frontend form
"""
import json
from pathlib import Path
from typing import Optional

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / "models" / "best_model.joblib"
INFO_PATH = BASE_DIR / "models" / "model_info.json"
FRONTEND_DIR = BASE_DIR / "frontend"

app = FastAPI(title="Credit Card Approval API", version="1.0.0")

# CORS lets the frontend (another port or a file) call this API
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load the model once when the server starts
if not MODEL_PATH.exists():
    raise RuntimeError("Model not found. Run the model notebook first (models/best_model.joblib).")
model = joblib.load(MODEL_PATH)
model_info = json.loads(INFO_PATH.read_text())
FEATURES = model_info["numeric_features"] + model_info["categorical_features"]


class Applicant(BaseModel):
    """Input data. Optional fields can be left empty (the model fills missing values)."""
    # KYC (only for records, NOT used for prediction)
    full_name: str = Field(..., min_length=2, examples=["Shobhit Devkota"])
    nagarita_no: str = Field(..., min_length=5, examples=["27-01-74-01234"])

    # personal
    gender: str
    age: int = Field(..., ge=18, le=80)
    marital_status: Optional[str] = None
    education: Optional[str] = None
    district: Optional[str] = None
    dependents: int = Field(0, ge=0, le=10)
    owns_home: str = "No"
    kyc_verified: str = "Yes"

    # job
    employment_status: str
    occupation: Optional[str] = None
    years_employed: Optional[float] = Field(None, ge=0)
    monthly_income_npr: Optional[float] = Field(None, ge=0)

    # bank
    bank_name: str
    account_type: str
    account_age_years: Optional[float] = Field(None, ge=0)
    avg_monthly_balance_npr: Optional[float] = Field(None, ge=0)
    existing_loans: int = Field(0, ge=0)
    existing_loan_emi_npr: float = Field(0, ge=0)

    # credit history
    late_payments_12m: Optional[int] = Field(None, ge=0)
    credit_utilization: Optional[float] = Field(None, ge=0, le=1)
    previous_default: int = Field(0, ge=0, le=1)
    credit_limit_requested_npr: float = Field(..., gt=0)


@app.get("/health")
def health():
    return {"status": "ok", "model": model_info["best_model"]}


@app.get("/options")
def options():
    """Dropdown values for the frontend."""
    return model_info["categories"]


@app.post("/predict")
def predict(applicant: Applicant):
    data = applicant.model_dump()
    row = {f: data.get(f) for f in FEATURES}
    df = pd.DataFrame([row])
    try:
        prob = float(model.predict_proba(df)[0, 1])
    except Exception as e:  # keep error message simple for beginners
        raise HTTPException(status_code=400, detail=f"Prediction failed: {e}")

    approved = prob >= 0.5
    if data["kyc_verified"] == "No":
        reason = "KYC is not verified. Complete KYC to improve your chance."
    elif approved:
        reason = "Profile looks healthy for this credit limit."
    else:
        reason = "Risk looks high (check late payments, balance, income vs requested limit)."

    return {
        "applicant": applicant.full_name,
        "approved": approved,
        "decision": "APPROVED" if approved else "REJECTED",
        "approval_probability": round(prob, 4),
        "reason": reason,
        "model_used": model_info["best_model"],
    }


# Serve the frontend at /app (so everything works with one command)
if FRONTEND_DIR.exists():
    app.mount("/app", StaticFiles(directory=FRONTEND_DIR, html=True), name="frontend")