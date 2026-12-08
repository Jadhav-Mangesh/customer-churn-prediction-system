"""
Module: src.training.preprocessing
Description: Data preprocessing pipeline with ColumnTransformer to prevent leakage.
Author: Mangesh Jadhav
"""

from typing import List, Tuple, Dict, Any

import pandas as pd
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder, LabelEncoder
from sklearn.pipeline import Pipeline

from src.utils.logger import get_logger

logger = get_logger(__name__)


def create_preprocessor(
    numeric_features: List[str],
    categorical_features: List[str],
) -> Tuple[ColumnTransformer, LabelEncoder]:
    """
    Create ColumnTransformer for preprocessing.
    
    **Critical for preventing data leakage:**
    - fit() is called ONLY on training data
    - transform() is applied to all splits (train, validation, test)
    
    Args:
        numeric_features: List of numeric column names
        categorical_features: List of categorical column names
        
    Returns:
        Tuple of (preprocessor ColumnTransformer, target label encoder)
        
    Example:
        preprocessor, label_encoder = create_preprocessor(
            numeric_features=['tenure', 'monthly_charges'],
            categorical_features=['contract_type', 'internet_service']
        )
    """
    logger.info(
        "Creating preprocessor for %d numeric + %d categorical features",
        len(numeric_features),
        len(categorical_features)
    )
    
    # Numeric pipeline: StandardScaler
    numeric_transformer = Pipeline(
        steps=[("scaler", StandardScaler())]
    )
    
    # Categorical pipeline: OneHotEncoder with drop='first' to avoid multicollinearity
    categorical_transformer = Pipeline(
        steps=[
            (
                "onehot",
                OneHotEncoder(
                    sparse_output=False,
                    handle_unknown="ignore",
                    drop="first"
                )
            )
        ]
    )
    
    # Combine pipelines
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_features),
            ("cat", categorical_transformer, categorical_features),
        ],
        remainder="passthrough"
    )
    
    # Label encoder for target variable (Churn: Yes/No -> 1/0)
    label_encoder = LabelEncoder()
    
    logger.info("Preprocessor created successfully")
    return preprocessor, label_encoder


def identify_feature_types(df: pd.DataFrame) -> Tuple[List[str], List[str]]:
    """
    Automatically identify numeric and categorical features.
    
    Args:
        df: Input DataFrame (excluding target column)
        
    Returns:
        Tuple of (numeric_features, categorical_features)
    """
    numeric_features = df.select_dtypes(include=[np.number]).columns.tolist()
    categorical_features = df.select_dtypes(include=["object"]).columns.tolist()
    
    logger.info(
        "Identified %d numeric + %d categorical features",
        len(numeric_features),
        len(categorical_features)
    )
    
    return numeric_features, categorical_features


def preprocess_data(
    X_train: pd.DataFrame,
    X_validation: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_validation: pd.Series,
    y_test: pd.Series,
    preprocessor: ColumnTransformer,
    label_encoder: LabelEncoder,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Fit preprocessor on training data, then transform all splits.
    
    **Data Leakage Prevention:**
    - preprocessor.fit() is called ONLY on X_train
    - transform() is applied to validation and test (they don't influence scaling)
    - label_encoder.fit() is called ONLY on y_train
    
    Args:
        X_train: Training features
        X_validation: Validation features
        X_test: Test features
        y_train: Training target
        y_validation: Validation target
        y_test: Test target
        preprocessor: ColumnTransformer instance
        label_encoder: LabelEncoder for target
        
    Returns:
        Tuple of (X_train_scaled, X_validation_scaled, X_test_scaled,
                 y_train_encoded, y_validation_encoded, y_test_encoded)
    """
    logger.info("Fitting preprocessor on training data (size: %d)", len(X_train))
    
    # Fit on training data only
    X_train_scaled = preprocessor.fit_transform(X_train)
    
    # Transform validation and test (no fitting)
    logger.info("Transforming validation data (size: %d)", len(X_validation))
    X_validation_scaled = preprocessor.transform(X_validation)
    
    logger.info("Transforming test data (size: %d)", len(X_test))
    X_test_scaled = preprocessor.transform(X_test)
    
    # Encode target variable
    logger.info("Encoding target variable on training data")
    y_train_encoded = label_encoder.fit_transform(y_train)
    y_validation_encoded = label_encoder.transform(y_validation)
    y_test_encoded = label_encoder.transform(y_test)
    
    logger.info("Preprocessing complete")
    logger.info(
        "Scaled shapes - Train: %s, Validation: %s, Test: %s",
        X_train_scaled.shape,
        X_validation_scaled.shape,
        X_test_scaled.shape
    )
    
    return (
        X_train_scaled,
        X_validation_scaled,
        X_test_scaled,
        y_train_encoded,
        y_validation_encoded,
        y_test_encoded,
    )


def handle_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    """
    Handle missing values in the dataset.
    
    Strategy:
    - Numeric: Fill with median
    - Categorical: Fill with mode
    
    Args:
        df: Input DataFrame
        
    Returns:
        DataFrame with missing values filled
    """
    logger.info("Checking for missing values")
    missing_count = df.isnull().sum().sum()
    
    if missing_count == 0:
        logger.info("No missing values detected")
        return df
    
    logger.warning("Missing values detected: %d", missing_count)
    
    # Numeric columns
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    for col in numeric_cols:
        if df[col].isnull().sum() > 0:
            median_val = df[col].median()
            df[col].fillna(median_val, inplace=True)
            logger.info("Filled %s with median: %.4f", col, median_val)
    
    # Categorical columns
    categorical_cols = df.select_dtypes(include=["object"]).columns
    for col in categorical_cols:
        if df[col].isnull().sum() > 0:
            mode_val = df[col].mode()[0]
            df[col].fillna(mode_val, inplace=True)
            logger.info("Filled %s with mode: %s", col, mode_val)
    
    logger.info("Missing value imputation complete")
    return df


def remove_outliers(
    df: pd.DataFrame,
    numeric_cols: List[str],
    method: str = "iqr",
    iqr_multiplier: float = 1.5
) -> pd.DataFrame:
    """
    Remove outliers using IQR or Z-score method.
    
    Args:
        df: Input DataFrame
        numeric_cols: List of numeric columns
        method: 'iqr' or 'zscore'
        iqr_multiplier: IQR multiplier (1.5 for standard, 3.0 for conservative)
        
    Returns:
        DataFrame with outliers removed
    """
    logger.info("Removing outliers using %s method", method)
    initial_rows = len(df)
    
    if method == "iqr":
        for col in numeric_cols:
            Q1 = df[col].quantile(0.25)
            Q3 = df[col].quantile(0.75)
            IQR = Q3 - Q1
            lower_bound = Q1 - iqr_multiplier * IQR
            upper_bound = Q3 + iqr_multiplier * IQR
            
            df = df[(df[col] >= lower_bound) & (df[col] <= upper_bound)]
            logger.debug(
                "Column %s: outliers outside [%.2f, %.2f]",
                col, lower_bound, upper_bound
            )
    
    final_rows = len(df)
    logger.info("Removed %d outlier rows (%.2f%%)", initial_rows - final_rows, 
                100 * (initial_rows - final_rows) / initial_rows)
    
    return df
