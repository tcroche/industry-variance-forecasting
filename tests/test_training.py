"""Check the time split, paired input ablation and best-epoch selection."""

import unittest

import numpy as np
import pandas as pd
import torch

from src.data import forecast_calendar
from src.dataset import VolatilityDataset, development_tensors
from src.models import CNNRegressor, LSTMRegressor
from src.train import TrainingConfig, fit, predict


class TrainingTests(unittest.TestCase):
    def setUp(self):
        dates = pd.bdate_range("2005-04-04", periods=245)
        self.daily = pd.DataFrame(
            np.random.default_rng(42).normal(0, 0.01, (len(dates), 3)),
            index=dates, columns=["A", "B", "market"],
        )
        self.calendar = forecast_calendar(dates)

    def test_validation_cannot_change_training_or_scaling(self):
        train, val, mean, std = development_tensors(self.daily, self.calendar, 66, "market")
        changed = self.daily.copy()
        changed.loc["2006":] *= 100
        train2, val2, mean2, std2 = development_tensors(changed, self.calendar, 66, "market")
        torch.testing.assert_close(mean, mean2)
        torch.testing.assert_close(std, std2)
        torch.testing.assert_close(train, train2)
        self.assertFalse(torch.equal(val[1], val2[1]))

    def test_mask_preserves_squared_returns_and_all_targets(self):
        signed = development_tensors(self.daily, self.calendar, 66, "signed")
        squared = development_tensors(self.daily, self.calendar, 66, "squared")
        for (x, y), (masked, other_y) in zip(signed[:2], squared[:2]):
            self.assertEqual(torch.count_nonzero(masked[..., 0]).item(), 0)
            torch.testing.assert_close(masked[..., 1], x[..., 1])
            torch.testing.assert_close(y, other_y)

    def test_market_control_masks_only_the_two_market_channels(self):
        masked = development_tensors(self.daily, self.calendar, 66, "market_masked")
        observed = development_tensors(self.daily, self.calendar, 66, "market")
        for (x, y), (control, other_y) in zip(observed[:2], masked[:2]):
            self.assertEqual(x.shape[-1], 4)
            torch.testing.assert_close(x[..., :2], control[..., :2])
            self.assertEqual(torch.count_nonzero(control[..., 2:]).item(), 0)
            self.assertGreater(torch.count_nonzero(x[..., 2:]).item(), 0)
            torch.testing.assert_close(y, other_y)

    def test_materialized_order_matches_individual_samples(self):
        training = self.calendar.loc[self.calendar["split"] == "train"]
        for length in (22, 66, 132):
            ds = VolatilityDataset(self.daily, training, length, "signed")
            train, _, mean, std = development_tensors(self.daily, self.calendar, length, "signed")
            for index in (0, 1, 2, len(ds) - 1):
                x, y = ds[index]
                torch.testing.assert_close(train[0][index], (x - mean) / std)
                torch.testing.assert_close(train[1][index], y)

    def test_test_period_is_rejected(self):
        calendar = self.calendar.copy()
        calendar.loc[calendar.index[-1], "split"] = "test"
        with self.assertRaisesRegex(ValueError, "test blocks"):
            development_tensors(self.daily, calendar, 66, "signed")

    def test_each_network_predicts_one_scalar_per_sample(self):
        for model_class in (LSTMRegressor, CNNRegressor):
            for length in (22, 66, 132):
                with self.subTest(model=model_class.__name__, length=length):
                    model = model_class(4)
                    output = model(torch.randn(1, length, 4))
                    self.assertEqual(output.shape, (1,))
                    self.assertTrue(torch.isfinite(output).all())

    def test_early_stopping_keeps_first_epoch_on_tied_validation_losses(self):
        train, val, _, _ = development_tensors(self.daily, self.calendar, 22, "signed")
        # A zero learning rate forces identical losses. The first epoch wins ties.
        config = TrainingConfig(max_epochs=4, patience=1, learning_rate=0.0)
        model, history, best = fit(LSTMRegressor, train, val, seed=2, config=config)
        self.assertEqual((best, len(history)), (1, 2))
        predicted = predict(model, val[0], config.batch_size)
        self.assertAlmostEqual((predicted - val[1]).square().mean().item(),
                               history[best - 1]["validation_mse"])

    def test_early_stopping_restores_weights_after_validation_loss_increases(self):
        class LinearRegressor(torch.nn.Module):
            def __init__(self, channels):
                super().__init__()
                self.head = torch.nn.Linear(channels, 1)
                torch.nn.init.zeros_(self.head.weight)

            def forward(self, x):
                return self.head(x[:, -1]).squeeze(-1)

        # Training pushes the slope towards +1 while validation requires -1.
        y = torch.tensor([-1.0, 1.0])
        x = y.reshape(2, 1, 1)
        config = TrainingConfig(batch_size=2, learning_rate=0.1, max_epochs=4, patience=1)
        model, history, best = fit(LinearRegressor, (x, y), (x, -y), seed=0, config=config)
        self.assertEqual((best, len(history)), (1, 2))
        self.assertGreater(history[1]["validation_mse"], history[0]["validation_mse"])
        restored_mse = (predict(model, x, config.batch_size) + y).square().mean().item()
        self.assertAlmostEqual(restored_mse, history[0]["validation_mse"])
