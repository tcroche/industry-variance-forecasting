"""Check the information available at the close of each forecast day."""

import unittest

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from src.baselines import baseline_arrays, losses_by_block, validation_scores
from src.data import MAX_LOOKBACK, forecast_calendar
from src.dataset import VolatilityDataset


class ForecastTests(unittest.TestCase):
    def setUp(self):
        dates = pd.bdate_range("2001-01-02", periods=MAX_LOOKBACK + 10)
        values = np.arange(1, len(dates) + 1) / 10000
        self.daily = pd.DataFrame({"A": values, "B": -2 * values, "market": -values}, index=dates)
        self.calendar = forecast_calendar(dates)

    def test_har_windows_and_five_day_target(self):
        sectors = self.daily[["A", "B"]]
        features, target = baseline_arrays(sectors, self.calendar)
        first = MAX_LOOKBACK
        for column, window in enumerate([5, 22, 66]):
            history = sectors.iloc[first - window:first]
            np.testing.assert_allclose(np.exp(features[0, :, column]), history.pow(2).sum())
        future = sectors.iloc[first:first + 5]
        np.testing.assert_allclose(np.exp(target[0]), future.pow(2).sum())
        np.testing.assert_allclose(features[1, :, 0], target[0])

    def test_future_change_affects_target_only_for_that_forecast(self):
        original = VolatilityDataset(self.daily, self.calendar)
        changed = self.daily.copy()
        changed.iloc[MAX_LOOKBACK, 0] *= 10
        modified = VolatilityDataset(changed, self.calendar)
        x, y = original[0]
        x_new, y_new = modified[0]
        torch.testing.assert_close(x, x_new)
        self.assertNotEqual(y.item(), y_new.item())
        np.testing.assert_allclose(x[:, 0], self.daily["A"].iloc[MAX_LOOKBACK - 66:MAX_LOOKBACK])

    def test_batch_shapes_and_channel_order(self):
        for mode, channels in [("squared", 1), ("signed", 2), ("market", 4)]:
            dataset = VolatilityDataset(self.daily, self.calendar, lookback=22, inputs=mode)
            x, y = next(iter(DataLoader(dataset, batch_size=3)))
            self.assertEqual(x.shape, (3, 22, channels))
            self.assertEqual(y.shape, (3,))
            r = self.daily["B"].iloc[MAX_LOOKBACK - 1]
            m = self.daily["market"].iloc[MAX_LOOKBACK - 1]
            expected = {
                "squared": [r ** 2],
                "signed": [r, r ** 2],
                "market": [r, r ** 2, m, m ** 2],
            }[mode]
            np.testing.assert_allclose(x[1, -1].numpy(), expected, rtol=1e-6)

    def test_loss_averages_industries_within_each_block(self):
        target = np.log([[2.0, 0.5], [1.0, 1.0]])
        losses = losses_by_block(target, np.zeros_like(target))
        np.testing.assert_allclose(losses["mse_log_rv"], [np.log(2) ** 2, 0])
        np.testing.assert_allclose(losses["qlike"], [0.25, 0])

    def test_validation_rejects_test_blocks(self):
        calendar = self.calendar.copy()
        calendar.loc[1, "split"] = "test"
        with self.assertRaisesRegex(ValueError, "training and validation"):
            validation_scores(self.daily[["A", "B"]], calendar)
