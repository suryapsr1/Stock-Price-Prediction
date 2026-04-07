# Stock Price Forecasting

This project forecasts stock closing prices using:
- Linear Regression
- Random Forest Regressor
- Ridge Regression
- LSTM

## Project Structure

- `stock_price_forecasting.py` - main entrypoint script
- `stock_forecasting/config.py` - configuration constants
- `stock_forecasting/data.py` - stock data download and validation
- `stock_forecasting/features.py` - feature engineering and sequence creation
- `stock_forecasting/models.py` - model training and evaluation
- `stock_forecasting/visualization.py` - plotting helpers
- `stock_forecasting/pipeline.py` - end-to-end orchestration

## Setup

```bash
pip install -r requirements.txt
```

## Run

```bash
python stock_price_forecasting.py
```

