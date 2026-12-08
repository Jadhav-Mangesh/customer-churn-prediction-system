"""
EDA, Leak-Free Preprocessing, and 3-Model Comparison
Dataset: IBM Telco Customer Churn (Kaggle: blastchar/telco-customer-churn)
Author: Mangesh Jadhav
"""

import json
import os
import warnings

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

warnings.filterwarnings("ignore")

DATA_PATH = os.path.join("data", "raw", "WA_Fn-UseC_-Telco-Customer-Churn.csv")
EDA_DIR = os.path.join("results", "eda")
os.makedirs(EDA_DIR, exist_ok=True)
os.makedirs("models", exist_ok=True)


def load_and_clean_data(path: str) -> pd.DataFrame:
    print("=" * 70)
    print("1. DATA LOADING & QUALITY INSPECTION")
    print("=" * 70)
    df = pd.read_csv(path)
    print(f"Raw shape: {df.shape}")

    # Convert TotalCharges from object to numeric (blank strings become NaN)
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    missing_tc = df["TotalCharges"].isna().sum()
    print(f"Missing/invalid TotalCharges converted to NaN: {missing_tc}")

    # Remove duplicate records
    dupes = df.duplicated().sum()
    if dupes > 0:
        df = df.drop_duplicates()
    print(f"Duplicate rows removed: {dupes}")

    # Drop customerID to prevent identifier overfitting
    if "customerID" in df.columns:
        df = df.drop(columns=["customerID"])

    # Encode target variable
    df["Churn"] = df["Churn"].map({"Yes": 1, "No": 0})
    churn_rate = df["Churn"].mean() * 100
    print(f"Class balance -> No Churn: {100 - churn_rate:.2f}%, Churn: {churn_rate:.2f}%")

    # Outlier inspection (IQR method)
    num_cols = ["tenure", "MonthlyCharges", "TotalCharges"]
    print("\nOutlier Check (IQR Method):")
    for col in num_cols:
        q1, q3 = df[col].quantile(0.25), df[col].quantile(0.75)
        iqr = q3 - q1
        outliers = ((df[col] < (q1 - 1.5 * iqr)) | (df[col] > (q3 + 1.5 * iqr))).sum()
        print(f"  {col}: {outliers} outliers detected (retained as valid business values)")

    return df


def run_eda(df: pd.DataFrame) -> None:
    print("\n" + "=" * 70)
    print("2. EXPLORATORY DATA ANALYSIS (SAVING PLOTS TO results/eda/)")
    print("=" * 70)
    sns.set_theme(style="whitegrid")

    # 1. Target distribution
    plt.figure(figsize=(6, 4))
    ax = sns.countplot(x="Churn", hue="Churn", data=df, palette="Set2", legend=False)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["No Churn (0)", "Churn (1)"])
    plt.title("Customer Churn Distribution (Class Imbalance)")
    plt.tight_layout()
    plt.savefig(os.path.join(EDA_DIR, "01_churn_distribution.png"), dpi=150)
    plt.close()

    # 2. Churn by Contract Type
    plt.figure(figsize=(7, 4))
    sns.countplot(x="Contract", hue="Churn", data=df, palette="Set1")
    plt.title("Churn Count by Contract Type")
    plt.legend(title="Churn", labels=["No", "Yes"])
    plt.tight_layout()
    plt.savefig(os.path.join(EDA_DIR, "02_churn_by_contract.png"), dpi=150)
    plt.close()

    # 3. Numerical feature boxplots
    _fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for ax, col in zip(axes, ["tenure", "MonthlyCharges", "TotalCharges"]):
        sns.boxplot(x="Churn", y=col, hue="Churn", data=df, ax=ax, palette="Set2", legend=False)
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["No", "Yes"])
        ax.set_title(f"{col} vs Churn")
    plt.tight_layout()
    plt.savefig(os.path.join(EDA_DIR, "03_numerical_boxplots.png"), dpi=150)
    plt.close()

    # 4. Correlation heatmap
    plt.figure(figsize=(6, 5))
    corr = df[["SeniorCitizen", "tenure", "MonthlyCharges", "TotalCharges", "Churn"]].corr()
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0)
    plt.title("Numerical Feature Correlation Heatmap")
    plt.tight_layout()
    plt.savefig(os.path.join(EDA_DIR, "04_correlation_heatmap.png"), dpi=150)
    plt.close()

    print(f"Saved 4 EDA plots to {EDA_DIR}")


def build_preprocessor(X_train: pd.DataFrame) -> ColumnTransformer:
    num_cols = X_train.select_dtypes(include=["int64", "float64"]).columns.tolist()
    cat_cols = X_train.select_dtypes(include=["object", "category"]).columns.tolist()

    num_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    cat_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore", drop="first")),
    ])

    return ColumnTransformer([
        ("num", num_pipeline, num_cols),
        ("cat", cat_pipeline, cat_cols),
    ])


def evaluate_model(name: str, model, X_test, y_test) -> dict:
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]
    cm = confusion_matrix(y_test, y_pred)

    return {
        "Model": name,
        "Accuracy": round(accuracy_score(y_test, y_pred), 4),
        "Precision": round(precision_score(y_test, y_pred), 4),
        "Recall": round(recall_score(y_test, y_pred), 4),
        "F1-Score": round(f1_score(y_test, y_pred), 4),
        "ROC-AUC": round(roc_auc_score(y_test, y_prob), 4),
        "TN": int(cm[0, 0]),
        "FP": int(cm[0, 1]),
        "FN": int(cm[1, 0]),
        "TP": int(cm[1, 1]),
        "y_prob": y_prob,
    }


def main():
    df = load_and_clean_data(DATA_PATH)
    run_eda(df)

    # Stratified 80/20 split BEFORE preprocessing to prevent data leakage
    X = df.drop(columns=["Churn"])
    y = df["Churn"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    preprocessor = build_preprocessor(X_train)

    print("\n" + "=" * 70)
    print("3. TRAINING & COMPARING MODELS (WITH CLASS_WEIGHT='BALANCED')")
    print("=" * 70)

    models = {
        "Logistic Regression": Pipeline([
            ("preprocessor", preprocessor),
            ("classifier", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)),
        ]),
        "Decision Tree": Pipeline([
            ("preprocessor", preprocessor),
            ("classifier", DecisionTreeClassifier(max_depth=6, class_weight="balanced", random_state=42)),
        ]),
        "Random Forest (Baseline)": Pipeline([
            ("preprocessor", preprocessor),
            ("classifier", RandomForestClassifier(n_estimators=200, class_weight="balanced", random_state=42, n_jobs=-1)),
        ]),
    }

    results = []
    roc_data = {}

    for name, pipe in models.items():
        pipe.fit(X_train, y_train)
        metrics = evaluate_model(name, pipe, X_test, y_test)
        roc_data[name] = metrics.pop("y_prob")
        results.append(metrics)

    # Hyperparameter Tuning on Random Forest using Stratified 5-Fold CV
    print("\nTuning Random Forest with GridSearchCV (scoring='roc_auc')...")
    rf_pipe = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", RandomForestClassifier(class_weight="balanced", random_state=42, n_jobs=-1)),
    ])
    param_grid = {
        "classifier__n_estimators": [150, 300],
        "classifier__max_depth": [6, 10, None],
        "classifier__min_samples_split": [2, 10],
    }
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    grid = GridSearchCV(rf_pipe, param_grid, cv=cv, scoring="roc_auc", n_jobs=-1)
    grid.fit(X_train, y_train)

    best_rf = grid.best_estimator_
    print(f"Best RF Params: {grid.best_params_}")
    rf_tuned_metrics = evaluate_model("Random Forest (Tuned)", best_rf, X_test, y_test)
    roc_data["Random Forest (Tuned)"] = rf_tuned_metrics.pop("y_prob")
    results.append(rf_tuned_metrics)

    # Save comparison table
    results_df = pd.DataFrame(results).sort_values(by="ROC-AUC", ascending=False)
    print("\n" + "=" * 70)
    print("4. MODEL COMPARISON RESULTS (TEST SET)")
    print("=" * 70)
    print(results_df.to_string(index=False))
    results_df.to_csv(os.path.join(EDA_DIR, "model_comparison.csv"), index=False)

    # Plot combined ROC curves
    plt.figure(figsize=(7, 5))
    for name, probs in roc_data.items():
        fpr, tpr, _ = roc_curve(y_test, probs)
        auc_val = roc_auc_score(y_test, probs)
        plt.plot(fpr, tpr, label=f"{name} (AUC = {auc_val:.4f})")
    plt.plot([0, 1], [0, 1], "k--", label="Random Classifier")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate (Recall)")
    plt.title("ROC Curve Comparison")
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(os.path.join(EDA_DIR, "05_roc_curve_comparison.png"), dpi=150)
    plt.close()

    # Feature Importance Plot for Tuned Random Forest
    feature_names = best_rf.named_steps["preprocessor"].get_feature_names_out()
    importances = best_rf.named_steps["classifier"].feature_importances_
    top_idx = np.argsort(importances)[-15:]

    plt.figure(figsize=(8, 6))
    plt.barh(range(len(top_idx)), importances[top_idx], color="#2a9d8f")
    plt.yticks(range(len(top_idx)), [feature_names[i].split("__")[-1] for i in top_idx])
    plt.xlabel("Feature Importance")
    plt.title("Top 15 Churn Drivers (Tuned Random Forest)")
    plt.tight_layout()
    plt.savefig(os.path.join(EDA_DIR, "06_feature_importance.png"), dpi=150)
    plt.close()

    # Save Tuned Random Forest Pipeline & Metadata for API
    joblib.dump(best_rf, os.path.join("models", "rf_churn_pipeline_v1.joblib"))
    metadata = {
        "model_name": "RandomForestClassifier (Tuned)",
        "model_version": "1.0.0",
        "best_params": grid.best_params_,
        "metrics": rf_tuned_metrics,
        "feature_count": len(feature_names),
    }
    with open(os.path.join("models", "rf_model_metadata.json"), "w") as f:
        json.dump(metadata, f, indent=2)

    print(f"\nSaved comparison CSV, ROC curves, and Feature Importance plot to: {EDA_DIR}")
    print("Saved tuned pipeline to: models/rf_churn_pipeline_v1.joblib")


if __name__ == "__main__":
    main()