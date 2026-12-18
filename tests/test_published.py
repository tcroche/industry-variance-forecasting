"""Reconcile the five shared test CSVs without model weights or raw returns."""

import csv
import math
import unittest
from datetime import date
from pathlib import Path
from statistics import fmean, stdev


REPORT = Path(__file__).resolve().parents[1] / "report"
METRICS = ("mse_log_rv", "qlike")
PAIRS = (("har", "persistence"), ("lstm", "har"), ("cnn", "har"), ("cnn", "lstm"))


def rows(table):
    with (REPORT / f"test_{table}.csv").open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def newey_west_se(values):
    """Standard error of the mean with five Bartlett lags and no df correction."""
    mean = fmean(values)
    centered = [v - mean for v in values]
    ss = math.fsum(v * v for v in centered)
    for lag in range(1, 6):
        cross = math.fsum(a * b for a, b in zip(centered, centered[lag:]))
        ss += 2 * (1 - lag / 6) * cross
    return math.sqrt(ss) / len(values)


class PublishedResultsTests(unittest.TestCase):
    def test_calendar_matches_loss_dates(self):
        calendar = rows("calendar")
        dates = [r["forecast_date"] for r in calendar]
        self.assertEqual(len(dates), 502)
        self.assertEqual(dates, sorted(set(dates)))
        self.assertEqual(dates, [r["forecast_date"] for r in rows("blocks")])
        self.assertEqual(dates[0], "2016-01-05")
        self.assertEqual(calendar[-1]["target_end"], "2025-12-29")
        self.assertEqual(dates[1:], [r["target_end"] for r in calendar[:-1]])
        for r in calendar:
            self.assertEqual(r["split"], "test")
            t, start, end = (date.fromisoformat(r[k]) for k in ("forecast_date", "target_start", "target_end"))
            self.assertTrue(t < start < end, r)

    def test_summary_from_dates_and_seeds(self):
        summary, seeds, blocks = rows("summary"), rows("seed_scores"), rows("blocks")
        self.assertCountEqual([r["model"] for r in summary], ["persistence", "har", "lstm", "cnn"])
        self.assertCountEqual([(r["model"], r["seed"]) for r in seeds],
                              [(m, s) for m in ("lstm", "cnn") for s in ("0", "1", "2")])
        for r in summary:
            model = r["model"]
            for metric in METRICS:
                with self.subTest(model=model, metric=metric):
                    by_date = [float(b[f"{model}_{metric}"]) for b in blocks]
                    self.assertAlmostEqual(fmean(by_date), float(r[metric]), delta=1e-12)
                    scores = [float(s[metric]) for s in seeds if s["model"] == model]
                    if scores:
                        self.assertAlmostEqual(fmean(scores), float(r[metric]), delta=1e-12)
                        self.assertAlmostEqual(stdev(scores), float(r[metric + "_sd"]), delta=1e-12)
                    else:
                        self.assertEqual(r[metric + "_sd"], "")

    def test_eight_paired_comparisons(self):
        comparisons, blocks = rows("comparisons"), rows("blocks")
        keys = [(r["model"], r["reference"], r["metric"]) for r in comparisons]
        self.assertCountEqual(keys, [(a, b, m) for a, b in PAIRS for m in METRICS])
        for (a, b, m), r in zip(keys, comparisons):
            with self.subTest(model=a, reference=b, metric=m):
                self.assertEqual(int(r["blocks"]), len(blocks))
                differences = [float(d[f"{a}_{m}"]) - float(d[f"{b}_{m}"]) for d in blocks]
                self.assertAlmostEqual(fmean(differences), float(r["mean_difference"]), delta=1e-12)
                self.assertAlmostEqual(newey_west_se(differences), float(r["hac_se"]), delta=1e-12)
