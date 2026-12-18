"""Small deterministic examples. No network connection or original data needed."""

import unittest
from io import BytesIO
from zipfile import ZipFile

import numpy as np
import pandas as pd

from scripts.prepare_data import read_daily_table
from src.data import MAX_LOOKBACK, SAMPLE_END, SAMPLE_START, forecast_calendar, prepare_panel


class DataTests(unittest.TestCase):
    def test_select_value_weighted_table_and_convert_units(self):
        title = "Average Value Weighted Returns -- Daily"
        csv = (
            f"Example file\n\n  {title}\n,A,B,C\n20030102, 1.50,-99.99,-999\n\n"
            "Average Equal Weighted Returns -- Daily\n,A,B,C\n20030102,12,23,34\n\n"
        )
        raw = BytesIO()
        with ZipFile(raw, "w") as archive:
            archive.writestr("example.csv", csv)
        table = read_daily_table(raw.getvalue(), title)
        self.assertEqual(table.shape, (1, 3))
        self.assertAlmostEqual(table.loc["2003-01-02", "A"], 0.015)
        self.assertTrue(table[["B", "C"]].isna().all().all())

    def test_market_and_alignment(self):
        dates = pd.to_datetime([SAMPLE_START, "2001-01-03", SAMPLE_END])
        sectors = pd.DataFrame(0.01, index=dates, columns=range(49))
        factors = pd.DataFrame({"Mkt-RF": 0.0015, "RF": 0.0001}, index=dates)
        panel = prepare_panel(sectors, factors)
        np.testing.assert_allclose(panel["market"], 0.0016)
        with self.assertRaisesRegex(ValueError, "calendars"):
            prepare_panel(sectors, factors.drop(dates[1]))
        sectors.iloc[1, 2] = np.nan
        with self.assertRaisesRegex(ValueError, "Missing"):
            prepare_panel(sectors, factors)

    def test_five_session_grid_excludes_cross_boundary_and_partial_targets(self):
        for boundary, before, after in [
            ("2006-01-01", "train", "validation"),
            ("2016-01-01", "validation", "test"),
        ]:
            with self.subTest(boundary=boundary):
                cutoff = pd.Timestamp(boundary)
                past = pd.bdate_range(end=cutoff - pd.Timedelta(days=1), periods=MAX_LOOKBACK + 7)
                future = pd.bdate_range(start=cutoff, periods=10)
                dates = past.append(future)
                calendar = forecast_calendar(dates)
                self.assertEqual(calendar["split"].tolist(), [before, after])
                self.assertEqual(calendar["forecast_date"].tolist(), [past[-8], future[2]])
                self.assertEqual(calendar["target_start"].tolist(), [past[-7], future[3]])
                self.assertEqual(calendar["target_end"].tolist(), [past[-3], future[7]])
