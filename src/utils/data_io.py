"""
Module: src.utils.data_io
Description: Data loading, saving, and serialization utilities.
Author: Mangesh Jadhav
"""

import pickle
from pathlib import Path
from typing import Any, Union

import pandas as pd
import joblib

from src.utils.logger import get_logger

logger = get_logger(__name__)


def load_data(
    file_path: Union[str, Path],
    **kwargs: Any
) -> pd.DataFrame:
    """
    Load data from CSV or Parquet file.
    
    Args:
        file_path: Path to data file (CSV or Parquet)
        **kwargs: Additional arguments to pass to pandas read function
        
    Returns:
        Loaded DataFrame
        
    Raises:
        FileNotFoundError: If file doesn't exist
        ValueError: If file format is unsupported
        
    Example:
        df = load_data("data/raw/churn.csv")
    """
    file_path = Path(file_path)
    
    if not file_path.exists():
        logger.error("Data file not found: %s", file_path)
        raise FileNotFoundError(f"Data file not found: {file_path}")
    
    logger.info("Loading data from: %s", file_path)
    
    if file_path.suffix.lower() == ".csv":
        df = pd.read_csv(file_path, **kwargs)
    elif file_path.suffix.lower() in [".parquet", ".pq"]:
        df = pd.read_parquet(file_path, **kwargs)
    else:
        logger.error("Unsupported file format: %s", file_path.suffix)
        raise ValueError(f"Unsupported file format: {file_path.suffix}")
    
    logger.info("Data loaded successfully. Shape: %s", df.shape)
    return df


def save_data(
    df: pd.DataFrame,
    file_path: Union[str, Path],
    format: str = "csv",
    **kwargs: Any
) -> None:
    """
    Save DataFrame to CSV or Parquet.
    
    Args:
        df: DataFrame to save
        file_path: Output file path
        format: 'csv' or 'parquet'
        **kwargs: Additional arguments for pandas save functions
        
    Raises:
        ValueError: If format is unsupported
    """
    file_path = Path(file_path)
    file_path.parent.mkdir(parents=True, exist_ok=True)
    
    logger.info("Saving data to: %s", file_path)
    
    if format.lower() == "csv":
        df.to_csv(file_path, index=False, **kwargs)
    elif format.lower() in ["parquet", "pq"]:
        df.to_parquet(file_path, index=False, **kwargs)
    else:
        logger.error("Unsupported format: %s", format)
        raise ValueError(f"Unsupported format: {format}")
    
    logger.info("Data saved successfully. Shape: %s", df.shape)


def save_pickle(
    obj: Any,
    file_path: Union[str, Path]
) -> None:
    """
    Save object to pickle file using joblib.
    
    Args:
        obj: Object to save
        file_path: Output file path
        
    Example:
        save_pickle(preprocessor, "models/preprocessor.pkl")
    """
    file_path = Path(file_path)
    file_path.parent.mkdir(parents=True, exist_ok=True)
    
    logger.info("Saving object to: %s", file_path)
    joblib.dump(obj, file_path, compress=3)
    logger.info("Object saved successfully")


def load_pickle(file_path: Union[str, Path]) -> Any:
    """
    Load object from pickle file using joblib.
    
    Args:
        file_path: Path to pickle file
        
    Returns:
        Loaded object
        
    Raises:
        FileNotFoundError: If file doesn't exist
        
    Example:
        preprocessor = load_pickle("models/preprocessor.pkl")
    """
    file_path = Path(file_path)
    
    if not file_path.exists():
        logger.error("Pickle file not found: %s", file_path)
        raise FileNotFoundError(f"Pickle file not found: {file_path}")
    
    logger.info("Loading object from: %s", file_path)
    obj = joblib.load(file_path)
    logger.info("Object loaded successfully")
    return obj
