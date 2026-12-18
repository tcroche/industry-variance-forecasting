"""Synthetic-only tests for the final export and execution guard."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from scripts import evaluate_final as final


class FinalTests(unittest.TestCase):
    def setUp(self):
        dates = pd.bdate_range("2006-01-03", periods=502, name="forecast_date")
        self.losses = {m: pd.DataFrame({"mse_log_rv": np.full(502, 2.),
                                        "qlike": np.full(502, 5.)}, index=dates)
                       for m in final.MODELS}
        self.scores = pd.DataFrame({"mse_log_rv": [1., 2., 3.] * 2, "qlike": [3., 5., 7.] * 2},
                                   index=pd.MultiIndex.from_product([["lstm", "cnn"], range(3)],
                                                                    names=["model", "seed"]))

    def test_seed_sd_and_zero_time_uncertainty_are_distinct(self):
        tables = final.summarize(self.losses, self.scores)
        summary = tables["summary"].set_index("model")
        self.assertTrue(np.isnan(summary.loc["har", "mse_log_rv_sd"]))
        self.assertEqual(summary.loc["cnn", "qlike_sd"], 2.)
        self.assertEqual(summary.loc["lstm", "mse_log_rv_sd"], 1.)
        self.assertEqual(tables["comparisons"].hac_se.max(), 0.)
        self.assertEqual(tables["blocks"].shape, (502, 9))

    def test_missing_seed_or_inconsistent_mean_fails(self):
        with self.assertRaises(ValueError):
            final.summarize(self.losses, self.scores.iloc[:-1])
        self.scores.iloc[0, 0] += 1
        with self.assertRaises(AssertionError):
            final.summarize(self.losses, self.scores)

    def test_run_guard_precedes_preflight(self):
        with TemporaryDirectory() as temp, patch.object(final, "preflight") as preflight:
            folder = Path(temp)
            with patch.object(final, "REPORT", folder), patch.object(final, "FINAL", folder / "result"):
                final.FINAL.mkdir()
                with self.assertRaises(FileExistsError):
                    final.evaluate(folder, run=True)
                preflight.assert_not_called()
            with patch.object(final, "REPORT", folder), patch.object(final, "FINAL", folder / "new"):
                (folder / "test_summary.csv").touch()
                with self.assertRaises(FileExistsError):
                    final.evaluate(folder, run=True)
                preflight.assert_not_called()

    def test_preflight_has_no_inference(self):
        with patch.object(final, "preflight", return_value=(None, None, None)), \
             patch.object(final, "frozen_losses") as forecast:
            final.evaluate(Path.cwd())
            forecast.assert_not_called()
