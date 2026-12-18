"""Synthetic failure cases for the validation-only rehearsal."""

from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch

from scripts import rehearse_validation as rehearsal
from src.frozen import average_losses, load_network, score
from src.models import CNNRegressor


class RehearsalTests(unittest.TestCase):
    def test_prefix_stops_before_a_single_extra_line(self):
        def stream():
            yield b"date,A\r\n"
            yield b"2015-12-28,0.01\r\n"
            raise AssertionError("Reader continued beyond the last allowed observation.")

        digest = sha256(b"date,A\n2015-12-28,0.01\n").hexdigest()
        with patch.multiple(rehearsal, PREFIX_ROWS=1, PREFIX_HASH=digest):
            self.assertEqual(rehearsal.read_prefix(stream()).A.tolist(), [0.01])
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                rehearsal.read_prefix([b"date,A\n", b"2015-12-28,0.02\n"])

    def test_future_or_missing_market_is_rejected(self):
        frame = pd.DataFrame(0.01, index=pd.to_datetime(["2015-12-28", "2016-01-04"]),
                             columns=[*range(49), "market"])
        with self.assertRaisesRegex(ValueError, "cutoff"):
            rehearsal.validation_grid(frame, frame.index)
        with self.assertRaisesRegex(ValueError, "industries"):
            rehearsal.validation_grid(frame.drop(columns="market"), frame.index)
        frame.iloc[0, 0] = np.nan
        with self.assertRaisesRegex(ValueError, "industries"):
            rehearsal.validation_grid(frame.iloc[:1], frame.index)

    def test_shifted_reference_date_is_rejected_even_with_502_blocks(self):
        # A synthetic five-session grid ending on the last allowed target.
        history = pd.bdate_range(end="2006-01-06", periods=132)
        targets = pd.bdate_range("2006-01-09", "2015-12-28")
        # Keep both endpoints, omitting enough interior dates to form 502 blocks.
        dates = history.append(targets.delete(np.arange(1, len(targets) - 502 * 5 + 1)))
        frame = pd.DataFrame(0.01, index=dates, columns=[*range(49), "market"])
        reference = dates[131:-1:5]
        self.assertEqual(len(rehearsal.validation_grid(frame, reference)), 502)
        with self.assertRaisesRegex(ValueError, "calendar"):
            rehearsal.validation_grid(frame, reference + pd.Timedelta(days=1))

    def test_loss_of_average_forecast_would_be_a_different_estimator(self):
        dates = pd.DatetimeIndex(["2006-01-06"])
        target = np.zeros((1, 2))
        tables = {i: score(target, target + i - 1, dates) for i in range(3)}
        mean_loss = average_losses(tables, [0, 1, 2])
        self.assertAlmostEqual(mean_loss.mse_log_rv.iloc[0], 2 / 3)
        self.assertEqual(score(target, target, dates).mse_log_rv.iloc[0], 0.)

    def test_missing_seed_or_shifted_calendar_is_rejected(self):
        dates = pd.bdate_range("2006-01-06", periods=2)
        table = pd.DataFrame({"qlike": [0.2, 0.3]}, index=dates)
        with self.assertRaisesRegex(ValueError, "per seed"):
            average_losses({0: table, 1: table}, [0, 1, 2])
        with self.assertRaisesRegex(ValueError, "calendars"):
            average_losses({0: table, 1: table, 2: table.shift(freq="D")}, [0, 1, 2])

    def test_wrong_shape_and_non_finite_prediction_are_rejected(self):
        dates = pd.DatetimeIndex(["2006-01-06"])
        for prediction in (np.zeros((1, 1)), np.array([[0., np.nan]])):
            with self.assertRaisesRegex(ValueError, "forecast grid"):
                score(np.zeros((1, 2)), prediction, dates)

    def test_matching_mean_cannot_hide_block_or_label_errors(self):
        expected = pd.DataFrame({"loss": [0.25, 0.5]})
        for altered in (expected.iloc[::-1], expected.iloc[::-1].reset_index(drop=True),
                        expected.rename(columns={"loss": "other"})):
            with self.assertRaises(AssertionError):
                rehearsal.check_table(altered, expected)

    def test_checkpoint_bytes_metadata_and_scaling_are_checked(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "results").mkdir()
            path = root / "results/synthetic.pt"
            spec = {"lookback": 66, "inputs": "market", "parameters": 1475}
            torch.save({"model": "cnn", "lookback": 66, "inputs": "market", "seed": 0,
                        "epoch": 6, "mean": torch.zeros(4), "std": torch.ones(4),
                        "weights": CNNRegressor(4).state_dict()}, path)
            record = {"seed": 0, "epoch": 6, "file": "results/synthetic.pt",
                      "sha256": sha256(path.read_bytes()).hexdigest(),
                      "channel_mean": [0.] * 4, "channel_std": [1.] * 4}
            load_network(root, "cnn", spec, record)
            for change, message in [({"sha256": "0" * 64}, "SHA-256"),
                                    ({"seed": 1}, "metadata"),
                                    ({"channel_std": [2.] * 4}, "scaling")]:
                with self.assertRaisesRegex(ValueError, message):
                    load_network(root, "cnn", spec, record | change)
            with self.assertRaises(FileNotFoundError):
                load_network(root, "cnn", spec, record | {"file": "results/missing.pt"})
            with self.assertRaisesRegex(ValueError, "under results"):
                load_network(root, "cnn", spec, record | {"file": "results/.."})


if __name__ == "__main__":
    unittest.main()
