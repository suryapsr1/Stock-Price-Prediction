"""Plotting helpers."""

import matplotlib.pyplot as plt
import pandas as pd


def plot_close_series(df: pd.DataFrame) -> None:
    """Plot closing price over time."""
    plt.figure(figsize=(12, 6))
    plt.plot(df["Close"])
    plt.title("Stock Closing Price Over Time")
    plt.xlabel("Date")
    plt.ylabel("Price")
    plt.tight_layout()
    plt.show()


def plot_actual_vs_predicted(actual, predicted) -> None:
    """Plot actual and predicted values."""
    plt.figure(figsize=(10, 5))
    plt.plot(actual, label="Actual")
    plt.plot(predicted, label="Predicted")
    plt.legend()
    plt.tight_layout()
    plt.show()

