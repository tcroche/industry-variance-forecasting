"""Verify validation runs and assemble a compact, reproducible report snapshot."""

import argparse
from hashlib import sha256
from itertools import product
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.baselines import validation_scores
from src.data import PROCESSED, ROOT, load_development_data, save_bytes

KEY = ["model", "inputs", "lookback", "seed"]
METRICS = ["mse_log_rv", "qlike"]


def read_run(directory, dates):
    """Check completeness, the selected epoch and the two losses for every fit."""
    protocol = json.loads((directory / "protocol.json").read_text())
    scores = pd.read_csv(directory / "runs.csv", float_precision="round_trip")
    expected = set(product(("lstm", "cnn"), protocol["inputs"],
                           [protocol["lookback"]], protocol["seeds"]))
    if set(scores[KEY].itertuples(index=False, name=None)) != expected or len(scores) != len(expected):
        raise ValueError(f"Incomplete or duplicated configuration in {directory.name}")

    for row in scores.itertuples():
        label = f"{row.model}_{row.inputs}_{row.seed}"
        history = pd.read_csv(directory / f"{label}_history.csv")
        losses = pd.read_csv(directory / f"{label}_losses.csv", parse_dates=["forecast_date"])
        if not pd.DatetimeIndex(losses.forecast_date).equals(dates):
            raise ValueError(f"Different validation calendar for {label}")
        if not np.isfinite(losses[METRICS]).all().all():
            raise ValueError(f"Non-finite losses for {label}")
        best = history.loc[history.validation_mse.idxmin()]
        if best.epoch != row.best_epoch or len(history) != row.epochs:
            raise ValueError(f"Invalid checkpoint selection for {label}")
        np.testing.assert_allclose(best.validation_mse, row.mse_log_rv, rtol=1e-5)
        np.testing.assert_allclose(losses[METRICS].mean(), [row.mse_log_rv, row.qlike], rtol=1e-9)
    return protocol, scores


def combine_trials(tables):
    """Count exact reproductions once. Reject conflicting results for a trial."""
    combined = pd.concat(tables, ignore_index=True).drop_duplicates()
    if combined.duplicated(KEY).any():
        raise ValueError("Conflicting scores for the same configuration and seed.")
    return combined.sort_values(KEY).reset_index(drop=True)


def summarize(directories, output):
    daily, calendar = load_development_data()
    dates = pd.DatetimeIndex(calendar.loc[calendar.split == "validation", "forecast_date"])
    tables = []
    sources = {}
    common = None
    for directory in directories:
        protocol, scores = read_run(directory, dates)
        sources[directory.name] = {k: protocol.pop(k) for k in ("lookback", "inputs")}
        if common is not None and protocol != common:
            raise ValueError("Data, seeds, training settings or software versions differ.")
        common = protocol
        tables.append(scores)
    if common["data_sha256"] != sha256((PROCESSED / "daily_returns.csv").read_bytes()).hexdigest():
        raise ValueError("The processed dataset differs from the training snapshot.")

    runs = combine_trials(tables)
    groups = runs.groupby(["model", "inputs", "lookback", "parameters"])
    summary = groups.agg(
        n=("seed", "size"), mse_mean=("mse_log_rv", "mean"), mse_std=("mse_log_rv", "std"),
        qlike_mean=("qlike", "mean"), qlike_std=("qlike", "std"),
    ).reset_index()
    benchmarks = validation_scores(daily.drop(columns="market"), calendar)
    record = dict(common, sources=sources, validation_blocks=len(dates),
                  configurations=len(summary), distinct_fits=len(runs),
                  repeated_fits=sum(map(len, tables)) - len(runs))
    output.mkdir(parents=True, exist_ok=True)
    for name, table in [("runs", runs), ("summary", summary), ("baselines", benchmarks.reset_index())]:
        content = table.to_csv(index=False, float_format="%.12g", lineterminator="\n")
        save_bytes(output / f"validation_{name}.csv", content.encode())
    save_bytes(output / "validation_protocol.json", (json.dumps(record, indent=2) + "\n").encode())
    print(summary.round(6).to_string(index=False))
    print(f"{len(runs)} distinct fits, {record['repeated_fits']} exact repeats excluded.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directories", nargs="+", type=Path, help="Local validation run directories")
    parser.add_argument("--output", type=Path, default=ROOT / "results" / "summary")
    args = parser.parse_args()
    summarize(args.directories, args.output)
