"""Replay the frozen forecasts on validation only. There is no test option."""

import argparse
from datetime import datetime
from hashlib import sha256
from io import BytesIO
from itertools import islice
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.data import ROOT, forecast_calendar
from src.evaluation import paired_differences
from src.frozen import frozen_losses


REPORT = ROOT / "report"
# SHA-256 after CRLF -> LF. The data digest stops at the last validation target.
PROTOCOL_HASH = "85d0c88427cb67979cffddecbc8e82abfd930b8babb6435ff02f2962d177563a"
PREFIX_HASH = "b2f166651a19642001a8a4a88fdc6d82359e8d2e2c0e4056792a2424e891f1fe"
PREFIX_ROWS = 11302  # 132 + 5 * (1731 training + 1 crossing + 502 validation)
LAST_TARGET = pd.Timestamp("2015-12-28")
ATOL = 1e-10  # The committed CSV tables contain 12 significant digits.


def checked_bytes(content, expected, label):
    content = content.replace(b"\r\n", b"\n")
    if sha256(content).hexdigest() != expected:
        raise ValueError(f"{label} SHA-256 mismatch. Review the input before continuing.")
    return content


def read_prefix(stream):
    """Stop at the audited row budget, including the header. Never scan the tail."""
    data = b"".join(islice(stream, PREFIX_ROWS + 1))
    data = checked_bytes(data, PREFIX_HASH, "Development prefix")
    return pd.read_csv(BytesIO(data), index_col="date", parse_dates=["date"])


def validation_grid(daily, reference_dates):
    if (daily.shape[1] != 50 or not daily.columns.is_unique or "market" not in daily
            or not np.isfinite(daily.to_numpy()).all()):
        raise ValueError("Expected 49 complete industries and market returns.")
    if (daily.empty or not daily.index.is_unique or not daily.index.is_monotonic_increasing
            or daily.index.hasnans or daily.index[-1] != LAST_TARGET):
        raise ValueError("Invalid development dates or cutoff.")
    calendar = forecast_calendar(daily.index)
    blocks = calendar.loc[calendar.split.eq("validation")].reset_index(drop=True)
    dates = pd.DatetimeIndex(blocks.forecast_date)
    if (len(blocks) != 502 or not dates.equals(reference_dates)
            or blocks.target_start.min() != pd.Timestamp("2006-01-09")
            or blocks.target_end.max() != LAST_TARGET):
        raise ValueError("Validation calendar differs from the frozen grid.")
    return blocks


def check_table(actual, expected):
    """Require the same keys, dates and columns before comparing numerical values."""
    pd.testing.assert_index_equal(actual.index, expected.index)
    pd.testing.assert_index_equal(actual.columns, expected.columns)
    a, b = actual.to_numpy(dtype=float), expected.to_numpy(dtype=float)
    if not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("Non-finite score in comparison.")
    np.testing.assert_allclose(a, b, atol=ATOL, rtol=0)
    return float(np.max(np.abs(a - b)))


def verify(losses, scores, reference):
    budget = pd.read_csv(REPORT / "validation_budget.csv")
    chosen = budget.query("inputs == 'market' and lookback == 66").set_index(["model", "seed"])
    expected = chosen[["mse_log_rv_24", "qlike_24"]].rename(columns=lambda c: c[:-3])
    baseline = pd.read_csv(REPORT / "validation_baselines.csv", index_col="model")
    models = ["persistence", "har", "lstm", "cnn"]
    means = pd.DataFrame({name: losses[name].mean() for name in models}).T.rename_axis("model")
    expected_means = pd.concat([baseline, expected.groupby("model").mean()])
    spread = scores.groupby("model").std(ddof=1)
    blocks = pd.concat({name: losses[name] for name in models}, axis=1)
    blocks.columns = ["_".join(key) for key in blocks.columns]
    keys = ["model", "reference", "metric"]
    pairs = paired_differences(losses).set_index(keys)
    recorded = pd.read_csv(REPORT / "validation_comparisons.csv", index_col=keys)
    errors = {
        "seed_scores": check_table(scores.sort_index(), expected.sort_index()),
        "seed_sd": check_table(spread, expected.groupby("model").std(ddof=1)),
        "model_means": check_table(means.sort_index(), expected_means.sort_index()),
        "block_losses": check_table(blocks.sort_index(axis=1), reference.sort_index(axis=1)),
        "paired_statistics": check_table(pairs, recorded),
    }
    return means, spread, blocks, pairs, errors


def rehearse(root, save=False):
    content = checked_bytes((REPORT / "frozen_protocol.json").read_bytes(), PROTOCOL_HASH, "Protocol")
    protocol = json.loads(content)
    if torch.__version__ != protocol["torch"]:
        raise ValueError(f"Rehearsal requires PyTorch {protocol['torch']}.")
    torch.set_num_threads(min(4, torch.get_num_threads()))
    reference = pd.read_csv(REPORT / "validation_blocks.csv", index_col=0, parse_dates=[0])
    with (root / "data/processed/daily_returns.csv").open("rb") as stream:
        daily = read_prefix(stream)
    grid = validation_grid(daily, reference.index)
    losses, scores, rounding = frozen_losses(daily, grid, protocol, root)
    means, spread, blocks, pairs, errors = verify(losses, scores, reference)
    audit = {
        "split": "validation", "last_target": str(LAST_TARGET.date()),
        "protocol_sha256_lf": PROTOCOL_HASH, "prefix_sha256_lf": PREFIX_HASH,
        "torch": torch.__version__, "refit": False,
        "blocks": len(grid), "industries": daily.shape[1] - 1,
        "neural_predictions": len(scores) * len(grid) * (daily.shape[1] - 1),
        "baseline_predictions": 2 * len(grid) * (daily.shape[1] - 1),
        "absolute_tolerance": ATOL, "max_absolute_discrepancy": errors,
        "max_seed_mean_change_with_float64_target": rounding.to_dict(),
    }
    print("Validation only, 2006-2015. All reference checks passed.")
    print(means.to_string())
    print(pairs.to_string())
    print(json.dumps(audit, indent=2))
    if save:
        output = ROOT / "results/rehearsal" / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        output.mkdir(parents=True, exist_ok=False)
        tables = {"seed_scores": scores, "means": means, "seed_sd": spread,
                  "blocks": blocks, "comparisons": pairs}
        for name, table in tables.items():
            table.to_csv(output / f"{name}.csv", lineterminator="\n")
        (output / "audit.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
        print(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--asset-root", type=Path, default=ROOT,
                        help="Project root containing the original data/ and results/ folders")
    parser.add_argument("--save", action="store_true", help="Save a new local rehearsal directory")
    args = parser.parse_args()
    rehearse(args.asset_root.resolve(strict=True), args.save)
