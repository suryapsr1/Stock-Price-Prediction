"""Feature engineering functions for tabular and sequence models."""

import numpy as np
import pandas as pd


FEATURE_COLUMNS = [
    "lag1",
    "lag2",
    "lag3",
    "rolling_mean_5",
    "rolling_std_5",
    "rolling_mean_10",
    "rolling_std_10",
]


def build_tabular_features(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Build lag and rolling-window features for regression models."""
    enriched = df.copy()
    enriched["lag1"] = enriched["Close"].shift(1)
    enriched["lag2"] = enriched["Close"].shift(2)
    enriched["lag3"] = enriched["Close"].shift(3)

    enriched["ma7"] = enriched["Close"].rolling(window=7).mean()
    enriched["ma14"] = enriched["Close"].rolling(window=14).mean()
    enriched["volatility"] = enriched["Close"].rolling(window=5).std()
    enriched["rolling_mean_5"] = enriched["Close"].rolling(5).mean()
    enriched["rolling_std_5"] = enriched["Close"].rolling(5).std()
    enriched["rolling_mean_10"] = enriched["Close"].rolling(10).mean()
    enriched["rolling_std_10"] = enriched["Close"].rolling(10).std()
    enriched["open_lag1"] = enriched["Open"].shift(1)
    enriched["high_lag1"] = enriched["High"].shift(1)
    enriched["low_lag1"] = enriched["Low"].shift(1)
    enriched["volume_lag1"] = enriched["Volume"].shift(1)

    enriched = enriched.dropna()
    x_data = enriched[FEATURE_COLUMNS]
    y_data = enriched["Close"]
    return x_data, y_data


def create_sequences(data: np.ndarray, seq_length: int = 10) -> tuple[np.ndarray, np.ndarray]:
    """Create rolling sequences for LSTM input."""
    x_values, y_values = [], []
    for i in range(len(data) - seq_length):
        x_values.append(data[i : i + seq_length])
        y_values.append(data[i + seq_length])
    return np.array(x_values), np.array(y_values)

