"""Load one chronological, adjusted closing price series per instrument."""
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd


def clean(series):
    values = pd.to_numeric(series, errors="raise").astype(float)
    values.index = pd.to_datetime(series.index, errors="raise")
    if values.index.hasnans or not values.index.is_unique:
        raise ValueError("Dates must be valid and unique")
    values = values.dropna().sort_index()
    if values.empty or not np.isfinite(values).all() or (values <= 0).any():
        raise ValueError("Expected finite positive prices")
    return values.rename("price")


def sample():
    path = Path(matplotlib.get_data_path()) / "sample_data" / "goog.npz"
    with np.load(path) as data:
        rows = data["price_data"]
        return clean(pd.Series(rows["adj_close"], index=rows["date"]))


def csv_prices(path):
    table = pd.read_csv(path, index_col="Date")
    column = "Adj Close" if "Adj Close" in table else "Close"
    if column not in table:
        raise ValueError("CSV needs Date and Adj Close or Close")
    return clean(table[column])


def download(symbol, start, end):
    import yfinance as yf

    data = yf.download(symbol, start=start, end=end, auto_adjust=False,
                       multi_level_index=False, progress=False, timeout=15)
    if data.empty or "Adj Close" not in data:
        raise ValueError("No adjusted prices returned. Check symbol, dates and connection or use --csv.")
    return clean(data["Adj Close"])


def analysis(prices):
    """Adjusted prices already reflect distributions. Do not add dividends again."""
    return pd.DataFrame({
        "price": prices,
        "daily_return": prices.pct_change(),
        "log_return": np.log(prices).diff(),
        "drawdown": prices / prices.cummax() - 1,
    })


def compare(series):
    aligned = pd.DataFrame(series).dropna()
    if len(aligned) < 2:
        raise ValueError("Need two or more common dates")
    return aligned / aligned.iloc[0] - 1
