"""Model training and evaluation utilities."""

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_squared_error
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from tensorflow.keras.layers import LSTM, Dense
from tensorflow.keras.models import Sequential

from stock_forecasting.config import (
    LSTM_BATCH_SIZE,
    LSTM_EPOCHS,
    LSTM_SEQUENCE_LENGTH,
    RANDOM_STATE,
    TRAIN_SPLIT_RATIO,
)
from stock_forecasting.features import create_sequences


def train_and_evaluate_tabular_models(x_data: pd.DataFrame, y_data: pd.Series) -> dict[str, float]:
    """Train Linear, RandomForest, and Ridge and return MSE scores."""
    split_index = int(len(x_data) * TRAIN_SPLIT_RATIO)
    x_train, x_test = x_data.iloc[:split_index], x_data.iloc[split_index:]
    y_train, y_test = y_data.iloc[:split_index], y_data.iloc[split_index:]

    scaler = StandardScaler()
    x_train_scaled = scaler.fit_transform(x_train)
    x_test_scaled = scaler.transform(x_test)

    scores = {}

    linear_model = LinearRegression()
    linear_model.fit(x_train_scaled, y_train)
    linear_pred = linear_model.predict(x_test_scaled)
    scores["linear_regression_mse"] = mean_squared_error(y_test, linear_pred)

    rf_model = RandomForestRegressor(
        n_estimators=300,
        max_depth=18,
        min_samples_split=3,
        random_state=RANDOM_STATE,
    )
    rf_model.fit(x_train_scaled, y_train)
    rf_pred = rf_model.predict(x_test_scaled)
    scores["random_forest_mse"] = mean_squared_error(y_test, rf_pred)

    ridge_model = Ridge(alpha=1.0)
    ridge_model.fit(x_train_scaled, y_train)
    ridge_pred = ridge_model.predict(x_test_scaled)
    scores["ridge_regression_mse"] = mean_squared_error(y_test, ridge_pred)

    return scores


def train_and_evaluate_lstm(close_series: pd.Series) -> float:
    """Train an LSTM on close prices and return test MSE."""
    close_values = close_series.values.reshape(-1, 1)
    scaler = MinMaxScaler()
    scaled_data = scaler.fit_transform(close_values)

    x_seq, y_seq = create_sequences(scaled_data, LSTM_SEQUENCE_LENGTH)
    split_index = int(len(x_seq) * TRAIN_SPLIT_RATIO)
    x_train, x_test = x_seq[:split_index], x_seq[split_index:]
    y_train, y_test = y_seq[:split_index], y_seq[split_index:]

    x_train = x_train.reshape((x_train.shape[0], x_train.shape[1], 1))
    x_test = x_test.reshape((x_test.shape[0], x_test.shape[1], 1))

    model = Sequential(
        [
            LSTM(50, activation="relu", input_shape=(LSTM_SEQUENCE_LENGTH, 1)),
            Dense(1),
        ]
    )
    model.compile(optimizer="adam", loss="mse")
    model.fit(x_train, y_train, epochs=LSTM_EPOCHS, batch_size=LSTM_BATCH_SIZE, verbose=0)

    y_pred = model.predict(x_test, verbose=0)
    y_pred = scaler.inverse_transform(y_pred)
    y_test = scaler.inverse_transform(y_test.reshape(-1, 1))
    return float(mean_squared_error(y_test, y_pred))


def get_linear_predictions(
    x_data: pd.DataFrame, y_data: pd.Series
) -> tuple[np.ndarray, np.ndarray]:
    """Return actual and predicted values for plotting."""
    split_index = int(len(x_data) * TRAIN_SPLIT_RATIO)
    x_train, x_test = x_data.iloc[:split_index], x_data.iloc[split_index:]
    y_train, y_test = y_data.iloc[:split_index], y_data.iloc[split_index:]

    scaler = StandardScaler()
    x_train_scaled = scaler.fit_transform(x_train)
    x_test_scaled = scaler.transform(x_test)

    model = LinearRegression()
    model.fit(x_train_scaled, y_train)
    y_pred = model.predict(x_test_scaled)
    return y_test.values, y_pred

