"""Pydantic Request and Response Schemas | Author: Mangesh Jadhav"""
from typing import Any, List, Literal, Optional
from pydantic import BaseModel, Field, field_validator

class CustomerFeatures(BaseModel):
    customer_id: str = Field(...)
    gender: Literal["Male", "Female"]
    SeniorCitizen: Literal[0, 1]
    Partner: Literal["Yes", "No"]
    Dependents: Literal["Yes", "No"]
    tenure: int = Field(..., ge=0)
    PhoneService: Literal["Yes", "No"]
    MultipleLines: Literal["Yes", "No", "No phone service"]
    InternetService: Literal["DSL", "Fiber optic", "No"]
    OnlineSecurity: Literal["Yes", "No", "No internet service"]
    OnlineBackup: Literal["Yes", "No", "No internet service"]
    DeviceProtection: Literal["Yes", "No", "No internet service"]
    TechSupport: Literal["Yes", "No", "No internet service"]
    StreamingTV: Literal["Yes", "No", "No internet service"]
    StreamingMovies: Literal["Yes", "No", "No internet service"]
    Contract: Literal["Month-to-month", "One year", "Two year"]
    PaperlessBilling: Literal["Yes", "No"]
    PaymentMethod: Literal["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"]
    MonthlyCharges: float = Field(..., ge=0.0)
    TotalCharges: Optional[float] = Field(default=None, ge=0.0)

    @field_validator("TotalCharges", mode="before")
    @classmethod
    def coerce_blank_total_charges(cls, v: Any) -> Optional[float]:
        if v is None or (isinstance(v, str) and v.strip() == ""):
            return None
        return v

class BatchPredictionRequest(BaseModel):
    customers: List[CustomerFeatures] = Field(..., min_length=1)

class PredictionData(BaseModel):
    customer_id: str
    churn_prediction: int
    churn_probability: float
    risk_level: Literal["LOW", "MEDIUM", "HIGH"]

class SinglePredictionResponse(BaseModel):
    success: bool = True
    data: PredictionData
    message: str = "Prediction generated successfully"

class BatchPredictionResponse(BaseModel):
    success: bool = True
    data: List[PredictionData]
    total_processed: int
    message: str = "Batch predictions generated successfully"
