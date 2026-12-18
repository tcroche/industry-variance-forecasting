"""Verify exported scores using saved log forecasts alone. Run from the project root.

No project imports, return series, model objects or writes. The independent
calculation checks scoring and reporting, not the inputs used for inference.
"""

import csv
from datetime import datetime
from math import exp, fsum, isfinite, log, sqrt
from pathlib import Path
from statistics import stdev

import numpy as np


N, K = 502, 49
ATOL = 1e-10
MODELS = ("persistence", "har", "lstm", "cnn")
METRICS = ("mse_log_rv", "qlike")
PAIRS = (("har", "persistence"), ("lstm", "har"), ("cnn", "har"), ("cnn", "lstm"))
SEEDS = (0, 1, 2)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def day(label):
    dt = datetime.fromisoformat(str(label))
    require(dt.weekday() < 5 and 2016 <= dt.year <= 2025, f"Bad forecast date {label}")
    return dt.date().isoformat()


def labels(array, size):
    require(array.shape == (size,) and array.dtype.kind in "US", "Invalid label array")
    values = array.astype(str).tolist()
    require(len(set(values)) == size and all(v.strip() for v in values), "Empty or duplicate label")
    return values


def matrix(archive, name):
    values = archive[name]
    require(values.shape == (N, K) and values.dtype.kind == "f", f"Bad matrix {name}")
    require(np.isfinite(values).all(), f"Nonfinite entries in {name}")
    return values.astype(np.float64, copy=False)


def mean(values):
    return fsum(values) / len(values)


def score(y, forecasts):
    """Direct variance ratio and compensated sums across all industries."""
    sq, q = [], []
    for ys, preds in zip(y.tolist(), forecasts.tolist()):
        ratios = [exp(yt) / exp(a) for yt, a in zip(ys, preds)]
        sq.append(fsum((yt - a) ** 2 for yt, a in zip(ys, preds)) / K)
        q.append(fsum(r - log(r) - 1.0 for r in ratios) / K)
    return {"mse_log_rv": sq, "qlike": q}


def paired(x, y):
    """Replicate five-lag Bartlett HAC via six-term, zero-padded moving sums."""
    delta = [a - b for a, b in zip(x, y)]
    avg = mean(delta)
    width = 6
    centered = [0.0] * (width - 1) + [d - avg for d in delta] + [0.0] * (width - 1)
    ss = fsum(fsum(centered[j:j + width]) ** 2 for j in range(len(delta) + width - 1))
    return avg, sqrt(ss / width) / len(delta)


def read(name, columns):
    with (Path("report") / f"test_{name}.csv").open(encoding="utf-8-sig", newline="") as stream:
        records = csv.DictReader(stream)
        header = records.fieldnames or []
        require(len(header) == len(columns) and set(header) == set(columns), f"Invalid {name} schema")
        rows = list(records)
    require(all(None not in row and None not in row.values() for row in rows), f"Malformed {name}")
    return rows


def check(name, keys, expected):
    """Demand exact row identities, unique keys and correct missing SDs."""
    fields = list(next(iter(expected.values())))
    rows = read(name, [*keys, *fields])
    require(len(rows) == len(expected), f"Wrong row count in {name}")
    seen = set()
    errors = []
    for row in rows:
        key = tuple(row[k] for k in keys)
        if name == "blocks":
            key = (day(key[0]),)
        if name == "seed_scores":
            seed = float(key[1])
            require(seed in SEEDS, f"Unexpected seed {key}")
            key = (key[0], int(seed))
        require(key in expected and key not in seen, f"Unexpected or repeated {name} key {key}")
        seen.add(key)
        for field, value in expected[key].items():
            label = f"{name} {key} {field}"
            if value is None:
                require(not row[field].strip(), f"{label} should be empty")
                continue
            actual = float(row[field])
            error = abs(actual - value)
            require(isfinite(error) and error <= ATOL, f"{label} {actual} vs {value}")
            errors.append(error)
    require(seen == set(expected), f"Missing keys in {name}")
    if name == "blocks":
        require([day(r["forecast_date"]) for r in rows] == [k[0] for k in expected],
                "Date order differs between archive and CSV")
    print(f"{name}: {len(errors)} numeric cells checked, max absolute error {max(errors):.4g}")


def main():
    with np.load("results/final_2016_2025/predictions.npz", allow_pickle=False) as archive:
        dates = [day(d) for d in labels(archive["dates"], N)]
        require(len(set(dates)) == N and dates == sorted(dates), "Misordered forecast dates")
        require(dates[0].startswith("2016-") and dates[-1].startswith("2025-"), "Bad span")
        labels(archive["industries"], K)
        require(archive["target"].dtype == np.float64, "Expected float64 log targets")
        y = matrix(archive, "target")
        neural_y = y.astype(np.float32).astype(np.float64)
        losses = {m: score(y, matrix(archive, m)) for m in MODELS[:2]}
        seeds = {}
        for model in MODELS[2:]:
            each = [score(neural_y, matrix(archive, f"{model}_{s}")) for s in SEEDS]
            for s in SEEDS:
                seeds[model, s] = {m: mean(each[s][m]) for m in METRICS}
            losses[model] = {m: [mean(row) for row in zip(*(t[m] for t in each))] for m in METRICS}

    print(f"Forecast dates {dates[0]} to {dates[-1]}, {N} blocks and {K} industries")
    blocks = {(d,): {f"{model}_{m}": losses[model][m][j] for model in MODELS for m in METRICS}
              for j, d in enumerate(dates)}
    summary = {}
    for model in MODELS:
        entry = {m: mean(losses[model][m]) for m in METRICS}
        for m in METRICS:
            entry[m + "_sd"] = stdev(seeds[model, s][m] for s in SEEDS) if model in MODELS[2:] else None
        summary[model,] = entry
    comparisons = {}
    for a, b in PAIRS:
        for m in METRICS:
            avg, se = paired(losses[a][m], losses[b][m])
            comparisons[a, b, m] = {"blocks": N, "mean_difference": avg, "hac_se": se}
    check("blocks", ["forecast_date"], blocks)
    check("comparisons", ["model", "reference", "metric"], comparisons)
    check("seed_scores", ["model", "seed"], seeds)
    check("summary", ["model"], summary)

    for m in METRICS:
        a = losses["cnn"][m]
        b = losses["lstm"][m]
        cnn = sum(u < v for u, v in zip(a, b))
        lstm = sum(u > v for u, v in zip(a, b))
        print(f"{m}: CNN wins {cnn}/{N} ({100 * cnn / N:.2f}%), "
              f"LSTM wins {lstm}/{N} ({100 * lstm / N:.2f}%), ties {N - cnn - lstm}")
        for model in MODELS[2:]:
            gain = 100 * (1 - summary[model,][m] / summary["har",][m])
            print(f"{model} {m} relative loss reduction vs HAR: {gain:+.6f}%")
    print("All exported scores match saved forecasts.")


if __name__ == "__main__":
    main()
