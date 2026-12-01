"""
app.py
------
REST API exposing the predict function of model_pipeline.py with FastAPI.

Run: uvicorn app:app --reload --host 0.0.0.0 --port 8000
Docs: http://127.0.0.1:8000/docs
"""

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from model_pipeline import load_model, predict

MODEL_PATH = "model.joblib"

app = FastAPI(title="Care profiles of diabetic patients")
bundle = load_model(MODEL_PATH)
print(f"Model loaded from {MODEL_PATH}")


class PatientFeatures(BaseModel):
    age_mid: float
    num_lab_procedures: float
    num_medications: float
    number_diagnoses: float
    num_procedures_log: float
    number_outpatient_log: float
    number_emergency_log: float
    number_inpatient_log: float
    n_diab_meds: float
    n_med_changes: float
    insulin_used: int
    insulin_changed: int
    oral_used: int
    med_change: int
    a1c_tested: int
    a1c_high: int
    glu_tested: int
    glu_high: int
    adm_emergency: int
    adm_er_source: int

    model_config = {
        "json_schema_extra": {
            "example": {
                "age_mid": 65,
                "num_lab_procedures": 43,
                "num_medications": 16,
                "number_diagnoses": 7,
                "num_procedures_log": 0.69,
                "number_outpatient_log": 0,
                "number_emergency_log": 0,
                "number_inpatient_log": 0.69,
                "n_diab_meds": 2,
                "n_med_changes": 1,
                "insulin_used": 1,
                "insulin_changed": 1,
                "oral_used": 1,
                "med_change": 1,
                "a1c_tested": 1,
                "a1c_high": 0,
                "glu_tested": 0,
                "glu_high": 0,
                "adm_emergency": 1,
                "adm_er_source": 1,
            }
        }
    }


PROFILES = {
    0: "Closely monitored, stable glucose, low complexity",
    1: "Minimal treatment, few or no diabetes medications",
    2: "Intensive treatment, many drugs, therapy actively adjusted",
}


@app.post("/predict")
def predict_route(patient: PatientFeatures):
    """Return the care profile of one patient."""
    try:
        cluster = predict(bundle, patient.model_dump())
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    return {"cluster": cluster, "profile": PROFILES.get(cluster, "Unknown")}
