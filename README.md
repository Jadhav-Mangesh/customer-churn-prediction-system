# Customer Churn Prediction System

An end-to-end Machine Learning and FastAPI REST service that predicts telecom customer churn probability and assigns actionable retention risk tiers (`LOW`, `MEDIUM`, `HIGH`).

## 1. Dataset & Exploratory Data Analysis
- **Dataset Source:** IBM Telco Customer Churn dataset (`WA_Fn-UseC_-Telco-Customer-Churn.csv`, Kaggle: `blastchar/telco-customer-churn`), 7,043 customer records across 21 features.
- **Data Cleaning:** Dropped `customerID` to prevent identifier overfitting; coerced `TotalCharges` to numeric (11 blank strings converted to `NaN` and imputed via training-set median); verified 0 duplicate rows.
- **Class Imbalance:** 73.46% No Churn (`0`) vs. 26.54% Churn (`1`), handled via stratified 80/20 splitting and `class_weight="balanced"`.
- **Outlier Inspection:** Checked `tenure`, `MonthlyCharges`, and `TotalCharges` via the 1.5x IQR method (0 statistical outliers; valid business ranges retained).
- **Leak-Free Pipeline:** `ColumnTransformer` fits `SimpleImputer` + `StandardScaler` on numeric features and `SimpleImputer` + `OneHotEncoder(drop="first", handle_unknown="ignore")` on categorical features strictly on `X_train` (30 engineered features).
- **Visualizations (`results/eda/`):** Target distribution, churn by contract type, numerical boxplots, correlation heatmap, ROC curve comparison, and top-15 feature importances.

## 2. Model Evaluation & Comparison (Stratified 20% Test Set)
Tuned Random Forest via 5-fold `StratifiedKFold` `GridSearchCV` optimizing for ROC-AUC (`max_depth=6`, `min_samples_split=10`, `n_estimators=150`).

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC | Confusion Matrix (TN / FP / FN / TP) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Random Forest (Tuned)** | **0.7466** | **0.5143** | **0.8155** | **0.6308** | **0.8425** | **747 / 288 / 69 / 305** |
| Logistic Regression (Balanced) | 0.7381 | 0.5043 | 0.7834 | 0.6136 | 0.8417 | 747 / 288 / 81 / 293 |
| Decision Tree (`max_depth=6`) | 0.7381 | 0.5041 | 0.8182 | 0.6239 | 0.8256 | 734 / 301 / 68 / 306 |
| Random Forest (Baseline) | 0.7892 | 0.6305 | 0.4973 | 0.5561 | 0.8226 | 926 / 109 / 188 / 186 |

### Metric Selection & Why Accuracy Is Misleading
- **Why Accuracy Is Misleading:** Because 73.46% of customers stay, predicting "No Churn" for everyone yields 73.46% accuracy while catching 0% of churners. Similarly, the untuned Random Forest reaches 78.92% accuracy yet misses over half of actual churners (49.73% Recall).
- **Primary Metrics:** **Recall**, **F1-Score**, and **ROC-AUC** are prioritized because missing a churner (False Negative) costs far more in lost recurring revenue than offering a retention incentive to a loyal customer (False Positive).
- **Selected Model:** **Random Forest (Tuned)** achieved the highest **ROC-AUC (0.8425)** and **F1-Score (0.6308)** while capturing **81.55% of churners (305 / 374)**.

## 3. Setup & Running Instructions
```bash
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python eda_and_compare_models.py
python -m uvicorn src.api.main:app --host 0.0.0.0 --port 8000
python -m pytest -v
```
Swagger UI: `http://127.0.0.1:8000/docs`

### Docker Deployment
```bash
docker build -t churn-prediction-api:1.0.0 .
docker run -d -p 8000:8000 --name churn-api churn-prediction-api:1.0.0
```

## 4. API Endpoints & Sample Payloads
- `POST /predict` — Single-customer churn prediction and risk tier (`LOW` < 0.40, `MEDIUM` 0.40–0.69, `HIGH` >= 0.70)
- `POST /predict/batch` — Batch predictions for multiple customers (`{"customers": [...]}`)
- `GET /health` — Service health and model load status
- `GET /model-info` — Active model version, hyperparameters, feature count, and evaluation metrics

### Sample Request (`POST /predict`)
```json
{"customer_id": "CUST101", "gender": "Female", "SeniorCitizen": 0, "Partner": "Yes", "Dependents": "No", "tenure": 5, "PhoneService": "Yes", "MultipleLines": "No", "InternetService": "Fiber optic", "OnlineSecurity": "No", "OnlineBackup": "No", "DeviceProtection": "No", "TechSupport": "No", "StreamingTV": "Yes", "StreamingMovies": "Yes", "Contract": "Month-to-month", "PaperlessBilling": "Yes", "PaymentMethod": "Electronic check", "MonthlyCharges": 89.50, "TotalCharges": 447.50}
```

### Sample Response (`200 OK`)
```json
{"success": true, "data": {"customer_id": "CUST101", "churn_prediction": 1, "churn_probability": 0.8418, "risk_level": "HIGH"}, "message": "Prediction generated successfully"}
```

## 5. Assumptions, Limitations & Candidate Notes
- **Assumptions & Limitations:** Input records reflect active account snapshots matching the Telco schema; missing `TotalCharges` values represent zero-tenure accounts and are imputed using the training median; trained on static cross-sectional data without time-series usage logs.
- **Candidate Name:** Mangesh Jadhav
- **Date:** December 8, 2026
- **Repository Link:** https://github.com/Jadhav-Mangesh/customer-churn-prediction-system
- **Additional Notes:** Includes leak-free Scikit-Learn `ColumnTransformer` pipelines, Pydantic v2 validation, startup caching via FastAPI `lifespan`, model versioning/metadata, feature-importance plots, MLflow experiment tracking (`train.py`), automated pytest suite, and Docker support.
