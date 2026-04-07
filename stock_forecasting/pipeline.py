"""Orchestrates the stock forecasting workflow."""

from stock_forecasting.config import DEFAULT_END_DATE, DEFAULT_START_DATE, DEFAULT_TICKER
from stock_forecasting.data import download_stock_data
from stock_forecasting.features import build_tabular_features
from stock_forecasting.models import (
    get_linear_predictions,
    train_and_evaluate_lstm,
    train_and_evaluate_tabular_models,
)
from stock_forecasting.visualization import plot_actual_vs_predicted, plot_close_series


def run_pipeline(
    ticker: str = DEFAULT_TICKER,
    start_date: str = DEFAULT_START_DATE,
    end_date: str = DEFAULT_END_DATE,
) -> None:
    """Run end-to-end data, training, evaluation, and plotting."""
    df = download_stock_data(ticker=ticker, start=start_date, end=end_date)
    print(df.head())

    plot_close_series(df)
    x_data, y_data = build_tabular_features(df)

    print("\nClose price statistics:")
    print(df["Close"].describe())

    tabular_scores = train_and_evaluate_tabular_models(x_data, y_data)
    for model_name, mse in tabular_scores.items():
        print(f"{model_name}: {mse:.6f}")

    actual, predicted = get_linear_predictions(x_data, y_data)
    plot_actual_vs_predicted(actual, predicted)

    lstm_mse = train_and_evaluate_lstm(df["Close"].dropna())
    print(f"lstm_mse: {lstm_mse:.6f}")

