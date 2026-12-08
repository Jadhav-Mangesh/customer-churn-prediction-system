import pytest
from fastapi.testclient import TestClient
from src.api.main import app

@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c

SAMPLE = {"customer_id":"CUST101","gender":"Female","SeniorCitizen":0,"Partner":"Yes","Dependents":"No","tenure":5,"PhoneService":"Yes","MultipleLines":"No","InternetService":"Fiber optic","OnlineSecurity":"No","OnlineBackup":"No","DeviceProtection":"No","TechSupport":"No","StreamingTV":"Yes","StreamingMovies":"Yes","Contract":"Month-to-month","PaperlessBilling":"Yes","PaymentMethod":"Electronic check","MonthlyCharges":89.5,"TotalCharges":447.5}

def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200 and r.json()["model_loaded"] is True

def test_model_info(client):
    r = client.get("/model-info")
    assert r.status_code == 200 and r.json()["data"]["feature_count"] == 30

def test_predict(client):
    r = client.post("/predict", json=SAMPLE)
    assert r.status_code == 200 and r.json()["data"]["risk_level"] in ("LOW", "MEDIUM", "HIGH")

def test_predict_batch(client):
    r = client.post("/predict/batch", json={"customers": [SAMPLE, {**SAMPLE, "customer_id": "CUST102"}]})
    assert r.status_code == 200 and r.json()["total_processed"] == 2

def test_validation_422(client):
    r = client.post("/predict", json={**SAMPLE, "tenure": -1})
    assert r.status_code == 422 and r.json()["success"] is False
