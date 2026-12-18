"""Checks for the training budget comparison and the paired loss protocol."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch

from scripts.check_budget import check_prefix, needs_replay
from scripts.freeze_protocol import select_models
from scripts.run_experiments import train_trial
from src.data import load_development_data
from src.evaluation import newey_west_se, paired_differences
from src.train import TrainingConfig


class BudgetTests(unittest.TestCase):
    def test_development_loader_stops_before_test_values(self):
        with TemporaryDirectory() as temp, patch("src.data.PROCESSED", Path(temp)):
            path = Path(temp) / "daily_returns.csv"
            path.write_text("date,A\n2015-12-30,0.01\n2015-12-31,-0.01\n2016-01-04,withheld\n")
            daily, _ = load_development_data()
            self.assertEqual(daily.A.tolist(), [0.01, -0.01])

    def test_only_trajectories_cut_short_by_the_cap_need_replay(self):
        self.assertFalse(needs_replay(9, 6))
        self.assertFalse(needs_replay(12, 9))
        self.assertTrue(needs_replay(12, 10))
        self.assertTrue(needs_replay(12, 12))

    def test_grouped_integer_metadata_can_be_loaded_with_weights_only(self):
        examples = (torch.zeros(4, 22, 2), torch.full((4,), -8.0))
        dates = pd.date_range("2006-01-03", periods=2)
        with TemporaryDirectory() as temp:
            train_trial("lstm", "signed", np.int64(22), 0, TrainingConfig(max_epochs=1),
                        examples, examples, torch.zeros(2), torch.ones(2), dates, Path(temp))
            state = torch.load(Path(temp) / "lstm_signed_0.pt", weights_only=True)
            self.assertIs(type(state["lookback"]), int)
            self.assertEqual(state["lookback"], 22)

    def test_changed_early_training_path_is_detected(self):
        with TemporaryDirectory() as temp:
            path = Path(temp)
            history = pd.DataFrame({"epoch": range(1, 15), "validation_mse": np.arange(14.)})
            history.iloc[:12].to_csv(path / "base.csv", index=False)
            history.to_csv(path / "extended.csv", index=False)
            check_prefix(path / "base.csv", path / "extended.csv")
            history.loc[0, "validation_mse"] = 0.2
            history.to_csv(path / "extended.csv", index=False)
            with self.assertRaises(AssertionError):
                check_prefix(path / "base.csv", path / "extended.csv")

    def test_select_by_mean_mse_over_seeds_and_resolve_ties(self):
        rows = []
        for model in ("cnn", "lstm"):
            for mode, length in [("signed", 22), ("signed", 66), ("signed", 132),
                                 ("squared", 66), ("market_masked", 66), ("market", 66)]:
                # The market model wins on a single seed and on QLIKE only.
                for seed, mse in enumerate([0.1, 0.9, 0.9] if mode == "market" else [0.6] * 3):
                    rows.append({"model": model, "inputs": mode, "lookback": length,
                                 "seed": seed, "parameters": 10, "mse_log_rv_24": mse,
                                 "qlike_24": 0.1 if mode == "market" else 0.5})
        pairs = pd.DataFrame(rows)
        choices = select_models(pairs)
        self.assertTrue((choices.lookback == 22).all())
        self.assertTrue((choices.inputs == "signed").all())
        with self.assertRaisesRegex(ValueError, "one paired run"):
            select_models(pairs.iloc[1:])


class PairedLossTests(unittest.TestCase):
    def test_one_lag_by_hand(self):
        # Centered values [-1, -1, 1, 1] give sum of squares 4 and lag-one product sum 1.
        self.assertAlmostEqual(newey_west_se([1, 1, 3, 3], 1), np.sqrt(5) / 4)
        self.assertEqual(newey_west_se([3] * 8), 0)

    def test_pairing_preserves_direction_and_rejects_misaligned_dates(self):
        frame = pd.DataFrame({"mse_log_rv": np.arange(8.), "qlike": np.arange(8.)})
        losses = {"har": frame, "cnn": frame + 1, "lstm": frame + 3, "persistence": frame + 2}
        result = paired_differences(losses)
        self.assertTrue((result.loc[result.reference == "lstm", "mean_difference"] == -2).all())
        losses["cnn"] = losses["cnn"].iloc[::-1]
        with self.assertRaisesRegex(ValueError, "calendars"):
            paired_differences(losses)
