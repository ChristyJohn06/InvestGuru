# InvestGuru – Stock Market Analysis and Prediction

InvestGuru compares historical stock performance and tests a simple forecasting question. Can a long short-term memory (LSTM) network estimate the next closing price more accurately than repeating the last close?

[Analysis notebook](InvestGuru.ipynb) · [Prediction module](predict.py) · [Published paper](https://www.ijfmr.com/papers/2024/2/15402.pdf)

![Historical Google prices and one-step LSTM estimates for December 2007 through October 2008](docs/forecast.png)

## Example results

A CPU run with the default settings used 1,047 historical Google observations from Matplotlib's bundled sample, August 2004 to October 2008. The last 210 observations were held out. Errors are in the same units as the input prices.

| Method | Mean absolute error | Root mean squared error |
| --- | ---: | ---: |
| Previous close | 10.66 | 14.98 |
| LSTM | 10.99 | 15.30 |

The previous close performed better on both measures. The lines overlap closely because each estimate starts from the latest observed price. The chart shows a sequence of one-step estimates, not a forecast of the entire period made in advance.

## Quick start

Tested with Python 3.12. Run these commands from the repository folder in Windows PowerShell.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe predict.py
.\.venv\Scripts\python.exe -m unittest -v
```

On Linux or macOS, create the environment with `python3.12 -m venv .venv` and use `.venv/bin/python` for the remaining commands. For the interactive notebook, install JupyterLab in the same environment and open InvestGuru.ipynb.

### Choose an input

The default example works offline after installation. The following examples assume the environment is activated.

```sh
python predict.py --ticker AAPL --start 2020-01-01 --end 2024-01-01 --out outputs/apple
python predict.py --csv prices.csv --lookback 30 --epochs 12 --out outputs/local
```

Yahoo Finance requests use yfinance and exclude the end date. Data availability depends on the provider. For a local CSV, use one row per trading session with a unique ISO Date and a positive Adj Close or Close. Adjusted prices take priority. Missing prices are dropped. Raw Close can contain split jumps and excludes dividend adjustments. Use at least 100 observations with varying returns for the default settings.

## How it works

1. Sort prices by date, calculate daily and log returns, and measure drawdown from the running peak. The notebook also compares cumulative returns across common trading dates. It avoids adding dividends twice when using adjusted prices.
2. Reserve the last 20% of prices for evaluation. Fit the log-return mean and standard deviation on training data alone.
3. Train a 16-unit PyTorch LSTM and linear output layer on 30-return windows for 12 epochs with Adam and mean squared error. The default seed is 42.
4. Keep the weights fixed during evaluation. Convert each predicted log return to a price using the previous observed close. Use the final window to estimate the next observation after the data ends.

Each run writes analysis.csv, predictions.csv, metrics.json and forecast.png to the output folder. Reusing a folder replaces its results. The estimate follows the last data point, which may be historical. No trading strategy, transaction costs or profitability evaluation is included.

## Project background

InvestGuru began as a BCA team project at Yuvakshetra Institute of Management Studies, University of Calicut. The academic team comprised Sanjay U Menon, Mrithul Rajesh R, Christy John and Veena V Nair.

The original [stock analysis](Stock.ipynb) and [dividend comparison](Stock_Comparing_Dividend.ipynb) notebooks remain as historical records. They include saved errors and outdated calculations. Use InvestGuru.ipynb for the updated workflow. The PyTorch implementation and benchmark are a later extension. The report also discussed random forests and support vector machines. This release evaluates the LSTM against a previous-close baseline.

**Publication** — Veena V Nair, Mrithul Rajesh R, Sanjay U Menon, Christy John and Praveen S. [InvestGuru](https://www.ijfmr.com/papers/2024/2/15402.pdf), International Journal for Multidisciplinary Research, 2024.

**Repository maintainer** — [Christy John](https://github.com/ChristyJohn06), MCA graduate.

## License

MIT, as stated in the original repository. Third-party data remains subject to its providers' terms.
