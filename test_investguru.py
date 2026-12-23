import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from prices import clean, compare, csv_prices, sample, analysis
from predict import forecast, windows


class Tests(unittest.TestCase):
    def test_time_alignment(self):
        data = sample().iloc[:120]
        x, y, mean, std = windows(data, 10, 96)
        self.assertEqual(len(x), len(y) + 1)
        self.assertAlmostEqual(y[0].item()*std+mean, np.log(data.iloc[11]/data.iloc[10]))
        self.assertAlmostEqual(x[-1,-1,0].item()*std+mean, np.log(data.iloc[-1]/data.iloc[-2]))

    def test_future_changes_do_not_affect_past(self):
        prices = sample().iloc[:120]
        prior, _ = forecast(prices, epochs=2)
        changed = prices.copy()
        changed.iloc[100:] *= 2
        after, _ = forecast(changed, epochs=2)
        np.testing.assert_allclose(prior.lstm.iloc[:5], after.lstm.iloc[:5])
        np.testing.assert_allclose(prior.previous_close, prices.iloc[95:-1])
        self.assertTrue(np.isfinite(prior.lstm).all())

    def test_invalid_prices(self):
        for bad in ([0, 2], [-1, 5], [np.inf], [np.nan]):
            with self.assertRaises(ValueError):
                clean(pd.Series(bad))
        with self.assertRaises(ValueError):
            clean(pd.Series([2, 3], index=['2020-01-01']*2))
        with self.assertRaises(ValueError):
            forecast(sample().iloc[:10])

    def test_csv(self):
        with TemporaryDirectory() as directory:
            path = Path(directory)/'test.csv'
            path.write_text('Date,Close,Adj Close\n2020-01-02,10,9\n2020-01-01,8,7\n')
            self.assertEqual(csv_prices(path).tolist(), [7, 9])

    def test_returns(self):
        a = pd.Series([10., 20., 15.])
        b = pd.Series([6., 3.], index=[1, 2])
        self.assertEqual(analysis(a).drawdown.min(), -.25)
        self.assertEqual(compare({'A': a, 'B': b}).iloc[-1].tolist(), [-.25, -.5])
