"""Daily data and the common forecast calendar. All returns are decimals."""

from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
SAMPLE_START = "1971-03-12"
SAMPLE_END = "2025-12-31"
VALIDATION_START = "2006-01-01"
TEST_START = "2016-01-01"
HORIZON = 5
MAX_LOOKBACK = 132


def save_bytes(path, content):
    """Only replace an earlier file after a complete write."""
    with TemporaryDirectory(dir=path.parent) as temp_dir:
        temporary = Path(temp_dir) / path.name
        temporary.write_bytes(content)
        temporary.replace(path)


def prepare_panel(industries, factors):
    """Align the two sources and require a complete panel on the fixed sample."""
    if industries.shape[1] != 49 or not industries.columns.is_unique:
        raise ValueError("Expected 49 distinct industry portfolios.")
    for frame in (industries, factors):
        dates = frame.index
        if not dates.is_unique or not dates.is_monotonic_increasing or dates.hasnans:
            raise ValueError("Trading dates must be unique, valid and increasing.")

    panel = industries.loc[SAMPLE_START:SAMPLE_END].copy()
    market = factors.loc[SAMPLE_START:SAMPLE_END]
    if not panel.index.equals(market.index):
        raise ValueError("Trading calendars differ. Check the two archives.")
    if SAMPLE_START not in panel.index or SAMPLE_END not in panel.index:
        raise ValueError("Missing first or last session of the sample.")
    panel["market"] = market["Mkt-RF"] + market["RF"]
    if not np.isfinite(panel.to_numpy()).all():
        raise ValueError("Missing or non-finite returns in the selected sample.")
    return panel


def forecast_calendar(dates):
    """Use one five-session grid for every sector and every lookback.

    Position s is the first unknown return. The input ends at s-1 and
    the target ends at s+4. Discard targets that straddle a boundary.
    """
    starts = np.arange(MAX_LOOKBACK, len(dates) - HORIZON + 1, HORIZON)
    ends = starts + HORIZON - 1
    split = np.select(
        [dates < VALIDATION_START, dates < TEST_START],
        ["train", "validation"],
        default="test",
    )
    calendar = pd.DataFrame({
        "forecast_date": dates[starts - 1],
        "target_start": dates[starts],
        "target_end": dates[ends],
        "split": split[starts],
    })
    return calendar.loc[split[starts] == split[ends]].reset_index(drop=True)


def load_development_data():
    """Only make pre-test returns available for fitting and validation."""
    path = PROCESSED / "daily_returns.csv"
    dates = pd.read_csv(path, usecols=["date"], parse_dates=["date"])["date"]
    if not dates.is_monotonic_increasing or not dates.is_unique:
        raise ValueError("Expected trading dates in increasing order.")
    count = int(dates.searchsorted(pd.Timestamp(TEST_START)))
    daily = pd.read_csv(path, index_col="date", parse_dates=["date"], nrows=count)
    if daily.empty or daily.index[-1] >= pd.Timestamp(TEST_START):
        raise ValueError("Invalid development period.")
    return daily, forecast_calendar(daily.index)


def log_realized_variance(returns, positions, window):
    """Sum squared returns in [position - window, position), one row per block."""
    if window < 1 or np.any(positions < window) or np.any(positions > len(returns)):
        raise ValueError("The variance window extends beyond the available data.")
    squares = returns.to_numpy() ** 2
    variance = sum(squares[positions - lag] for lag in range(1, window + 1))
    if not np.isfinite(variance).all() or np.any(variance <= 0):
        raise ValueError("Log variance requires positive, finite sums of squares.")
    return np.log(variance)
