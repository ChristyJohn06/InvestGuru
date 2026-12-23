"""One-step forecasting with a fixed chronological holdout."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

from prices import analysis, csv_prices, download, sample


class ReturnModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.lstm = nn.LSTM(input_size=1, hidden_size=16, batch_first=True)
        self.head = nn.Linear(16, 1)

    def forward(self, x):
        seq, _ = self.lstm(x)
        return self.head(seq[:, -1]).squeeze(-1)


def windows(prices, lookback, split):
    if lookback < 1 or split < lookback + 32 or split >= len(prices):
        raise ValueError("Provide more observations or shorten the lookback")
    returns = np.diff(np.log(prices.to_numpy()))
    training = returns[:split - 1]
    mean, std = training.mean(), training.std()
    if std < 1e-10:
        raise ValueError("Training returns must vary")
    scaled = (returns - mean) / std
    # The last window has no known target. Reserve it for the next session.
    x = np.lib.stride_tricks.sliding_window_view(scaled, lookback)
    return (torch.tensor(x.copy(), dtype=torch.float32).unsqueeze(-1),
            torch.tensor(scaled[lookback:], dtype=torch.float32), mean, std)


def forecast(prices, lookback=30, epochs=12, seed=42):
    if epochs < 1:
        raise ValueError("epochs must be positive")
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    split = int(len(prices) * 0.8)
    x, y, mean, std = windows(prices, lookback, split)
    n = split - lookback - 1
    model = ReturnModel()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.003)
    for _ in range(epochs):
        for batch in torch.randperm(n).split(64):
            optimizer.zero_grad()
            loss = nn.functional.mse_loss(model(x[batch]), y[batch])
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

    model.eval()
    with torch.no_grad():
        estimated = model(x[n:]).numpy().astype(float) * std + mean
    predicted = prices.iloc[split-1:].to_numpy() * np.exp(estimated)
    if not np.isfinite(predicted).all():
        raise ValueError("Unstable forecast. Inspect input for price discontinuities.")
    table = pd.DataFrame({
        "actual": prices.iloc[split:],
        "lstm": predicted[:-1],
        "previous_close": prices.iloc[split-1:-1].to_numpy(),
    })
    metrics = {
        "observations": len(prices), "lookback": lookback, "epochs": epochs, "seed": seed,
        "trained_through": str(prices.index[split-1].date()),
        "test_start": str(table.index[0].date()), "test_rows": len(table),
        "last_observation": str(prices.index[-1].date()),
        "next_observation_estimate": float(predicted[-1]),
    }
    for column in ("lstm", "previous_close"):
        error = table[column] - table.actual
        metrics[column] = {"mae": float(error.abs().mean()),
                           "rmse": float(np.sqrt((error ** 2).mean()))}
    return table, metrics


def plot(table, path):
    from matplotlib.figure import Figure
    fig = Figure(figsize=(11, 5), layout="constrained")
    ax = fig.subplots()
    ax.plot(table.index, table.actual, color="#102b48", label="Observed", lw=2)
    ax.plot(table.index, table.lstm, color="#ba4618", label="LSTM", lw=1.4)
    ax.set(title="One session ahead · held-out observations", ylabel="Closing price")
    ax.grid(alpha=.18)
    ax.legend(frameon=False)
    fig.savefig(path, dpi=135)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--csv", type=Path)
    source.add_argument("--ticker")
    parser.add_argument("--start", default="2018-01-01")
    parser.add_argument("--end", help="exclusive end date")
    parser.add_argument("--lookback", type=int, default=30)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--out", type=Path, default=Path("outputs"))
    args = parser.parse_args()
    try:
        if args.csv:
            prices = csv_prices(args.csv)
            label = args.csv.name
        elif args.ticker:
            prices = download(args.ticker, args.start, args.end)
            label = args.ticker
        else:
            prices = sample()
            label = "Historical GOOG sample (2004–2008), not current prices"
        table, metrics = forecast(prices, args.lookback, args.epochs)
    except (ValueError, OSError, KeyError) as exc:
        parser.error(str(exc))
    stats = analysis(prices)
    metrics.update(source=label, holding_period_return=prices.iloc[-1]/prices.iloc[0]-1,
                   max_drawdown=stats.drawdown.min())
    args.out.mkdir(exist_ok=True, parents=True)
    table.to_csv(args.out / "predictions.csv", index_label="Date")
    stats.to_csv(args.out / "analysis.csv", index_label="Date")
    plot(table, args.out / "forecast.png")
    report = json.dumps(metrics, indent=2, ensure_ascii=False, allow_nan=False)
    (args.out / "metrics.json").write_text(report, encoding="utf-8")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
