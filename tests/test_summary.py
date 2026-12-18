"""Replaying an experiment must not change its statistical weight."""

import unittest

import pandas as pd

from scripts.summarize_validation import combine_trials


class SummaryTests(unittest.TestCase):
    def setUp(self):
        self.trial = pd.DataFrame([{
            "model": "lstm", "inputs": "signed", "lookback": 66, "seed": 0,
            "mse_log_rv": 0.7, "qlike": 0.4,
        }])

    def test_exact_repeat_counts_once(self):
        other_seed = self.trial.assign(seed=1)
        result = combine_trials([self.trial, other_seed, self.trial])
        self.assertEqual(result.seed.tolist(), [0, 1])

    def test_differing_repeat_requires_review(self):
        conflicting = self.trial.assign(qlike=0.3)
        with self.assertRaisesRegex(ValueError, "Conflicting"):
            combine_trials([self.trial, conflicting])
