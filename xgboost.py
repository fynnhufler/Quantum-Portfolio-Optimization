from __future__ import annotations
from typing import Dict, Any, List
from collections import defaultdict
import copy
import warnings
import pandas as pd
from sklearn.linear_model import LinearRegression
import numpy as np
import matplotlib.pyplot as plt
import json
import random
import xgboost as xgb
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error


def prepare_data(price_matrix):

    last_row = price_matrix[-1, :]  # Last row (t+1)
    second_last_row = price_matrix[-2, :]  # Second last row (t)
    

    y_train= (last_row - second_last_row) / second_last_row
    

    price_matrix = price_matrix[:-1, :]
    

    X_train = []
    
    # Iterate over each column (each stock)
    for i in range(price_matrix.shape[1]):
        stock_prices = price_matrix[:, i]
        

        feature_1 = np.mean(stock_prices[-10:])  # Simple 10-day moving average
        

        feature_2 = stock_prices[-1] - stock_prices[-2]
        

        feature_3 = np.std(stock_prices[-10:])
        

        features = [feature_1, feature_2, feature_3]
        X_train.append(features)
    

    X_train = np.array(X_train)
    
    return X_train, y_train

def _build_price_df(assets: Dict[str, dict]) -> pd.DataFrame:
    """Convert nested price dicts → DataFrame (index=date, columns=ticker)."""
    series: List[pd.Series] = [pd.Series(info["history"], name=tkr) for tkr, info in assets.items()]
    df = pd.concat(series, axis=1).sort_index().astype(float)
    
    # Ensure the index is in datetime format
    df.index = pd.to_datetime(df.index)
    
    return df

def load_input_data(filepath: str) -> Dict[str, Any]:
    """Load input data from JSON file."""
    with open(filepath, "r", encoding="utf-8") as f:
        data = json.load(f)
    return data["data"]



with open("input.json", "r") as f:
    data = json.load(f)  # Load the JSON data from the file
input_data1 = data["data"] # Get the 'data' section
assets1 = input_data1.get("assets", {})  # Get the 'assets' section
