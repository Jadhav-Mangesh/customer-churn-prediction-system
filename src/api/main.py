"""FastAPI REST Service for Customer Churn Prediction | Author: Mangesh Jadhav"""
import json, logging, os
from contextlib import asynccontextmanager
from typing import Any, Dict
import joblib, pandas as pd
from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from src.api.schemas import BatchPredictionRequest, BatchPredictionResponse, CustomerFeatures, PredictionData, SinglePredictionResponse

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)
MODEL_PATH = os.path.join("models", "rf_churn_pipeline_v1.joblib")
METADATA_PATH = os.path.join("models", "rf_model_metadata.json")
ml_artifacts: Dict[str, Any] = {}

def get_risk_level(probability: float) -> str:
    if probability >= 0.70:
        return "HIGH"
    if probability >= 0.40:
        return "MEDIUM"
    return "LOW"

@asynccontextmanager
async def lifespan(app: FastAPI):
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(f"Model artifact not found at {MODEL_PATH}")
    ml_artifacts["model"] = joblib.load(MODEL_PATH)
    if os.path.exists(METADATA_PATH):
        with open(METADATA_PATH, "r") as f:
            ml_artifacts["metadata"] = json.load(f)
    else:
        ml_artifacts["metadata"] = {"model_name": "RandomForestClassifier (Tuned)", "model_version": "1.0.0"}
    logger.info("Loaded rf_churn_pipeline_v1.joblib and metadata at startup.")
    yield
    ml_artifacts.clear()

app = FastAPI(title="Customer Churn Prediction API", version="1.0.0", lifespan=lifespan)

@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request: Request, exc: RequestValidationError):
    return JSONResponse(status_code=422, content={"success": False, "data": None, "message": "Invalid input payload or field types", "errors": exc.errors()})

@app.get("/health", tags=["Monitoring"])
def health_check():
    model_loaded = "model" in ml_artifacts
    if not model_loaded:
        raise HTTPException(status_code=503, detail="Model artifact is not loaded")
    return {"success": True, "status": "healthy", "model_loaded": model_loaded, "message": "Customer Churn Prediction API is operational"}

@app.get("/model-info", tags=["Monitoring"])
def model_info():
    if "metadata" not in ml_artifacts:
        raise HTTPException(status_code=503, detail="Model metadata unavailable")
    return {"success": True, "data": ml_artifacts["metadata"], "message": "Model metadata retrieved successfully"}

@app.post("/predict", response_model=SinglePredictionResponse, tags=["Prediction"])
def predict_single(customer: CustomerFeatures):
    model = ml_artifacts.get("model")
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    payload = customer.model_dump()
    customer_id = payload.pop("customer_id")
    prob = float(model.predict_proba(pd.DataFrame([payload]))[0][1])
    result = PredictionData(customer_id=customer_id, churn_prediction=int(prob >= 0.50), churn_probability=round(prob, 4), risk_level=get_risk_level(prob))
    return SinglePredictionResponse(success=True, data=result, message="Prediction generated successfully")

@app.post("/predict/batch", response_model=BatchPredictionResponse, tags=["Prediction"])
def predict_batch(request: BatchPredictionRequest):
    model = ml_artifacts.get("model")
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    records = [c.model_dump() for c in request.customers]
    customer_ids = [r.pop("customer_id") for r in records]
    probs = model.predict_proba(pd.DataFrame(records))[:, 1]
    predictions = [PredictionData(customer_id=cid, churn_prediction=int(p >= 0.50), churn_probability=round(float(p), 4), risk_level=get_risk_level(float(p))) for cid, p in zip(customer_ids, probs)]
    return BatchPredictionResponse(success=True, data=predictions, total_processed=len(predictions), message="Batch predictions generated successfully")
