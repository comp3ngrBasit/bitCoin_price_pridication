<div align="center">

# Bitcoin Price Forecasting: Data Pipeline and Evaluation Setup

**Time-series groundwork for BTC forecasting: live market data, leakage-free splits, windowed datasets and naive-baseline metrics.**

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-FF6F00?logo=tensorflow&logoColor=white)
![pandas](https://img.shields.io/badge/pandas-150458?logo=pandas&logoColor=white)
![Status](https://img.shields.io/badge/status-in%20progress-yellow)

</div>

## Problem

Price forecasts are easy to get wrong in a way that looks right: a random train/test split leaks future prices into training and inflates accuracy. This project sets up a BTC forecasting workflow that avoids that, so models can be compared fairly against a naive "tomorrow = today" baseline.

## What it does

1. **Ingests live data** from the CoinGecko API: 365 days of daily price, market cap and volume, merged into one DataFrame.
2. **Explores the series** with annotated price charts (highs, lows, recent window).
3. **Shows the leakage problem**: a random `train_test_split` next to a correct chronological 80/20 split.
4. **Builds windowed datasets** (window → horizon) for supervised sequence models.
5. **Defines evaluation metrics**: MAE, MSE, RMSE, MAPE and **MASE**, which scales error by the naive one-step forecast.

| Price history | Chronological train/test split |
|---|---|
| <img src="images/price_over_time.png" width="400"> | <img src="images/time_series.png" width="400"> |

## Project structure

```
bitcoin_price_pridcation.ipynb   # notebook (Colab)
bitcoin_prdication.py            # script export of the notebook
images/                          # charts from the notebook
snapshots.zip                    # original chart archive
```

## Run it

```bash
pip install requests pandas numpy matplotlib seaborn scikit-learn tensorflow
python bitcoin_prdication.py      # or open the notebook in Jupyter / Colab
```

The CoinGecko public API needs no key; free-tier rate limits apply.

## Next steps

- Train and compare dense, 1D-CNN and LSTM models on the windowed data
- Report every model's MASE against the naive baseline
- Add walk-forward validation and prediction intervals

> Educational project. Nothing here is financial advice.

## Author

**Abdul Basit**, AI/ML Engineer · [LinkedIn](https://www.linkedin.com/in/basit26) · [GitHub](https://github.com/comp3ngrBasit)
