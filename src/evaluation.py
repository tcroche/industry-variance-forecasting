"""Compare forecasts on an identical grid of non-overlapping five-session blocks."""

import numpy as np
import pandas as pd

COMPARISONS = (("har", "persistence"), ("lstm", "har"), ("cnn", "har"), ("cnn", "lstm"))
HAC_LAGS = 5


def newey_west_se(differences, lags=HAC_LAGS):
    """Standard error of the mean with Bartlett weights, without a df correction."""
    values = np.asarray(differences, dtype=np.float64)
    n = values.size
    if values.ndim != 1 or n < 2 or not 0 <= lags < n or not np.isfinite(values).all():
        raise ValueError("Expected a finite series of more blocks than lags.")
    centered = values - values.mean()
    total = centered @ centered
    for lag in range(1, lags + 1):
        weight = 1 - lag / (lags + 1)
        total += 2 * weight * (centered[lag:] @ centered[:-lag])
    return np.sqrt(max(total, 0.0)) / n


def paired_differences(losses):
    """Pair by forecast date after averaging losses over sectors and seeds."""
    dates = losses["har"].index
    if not dates.is_unique or not dates.is_monotonic_increasing:
        raise ValueError("Forecast dates must be unique and increasing.")
    if any(not table.index.equals(dates) for table in losses.values()):
        raise ValueError("Forecast calendars must match across models.")

    rows = []
    for model, reference in COMPARISONS:
        for metric in ("mse_log_rv", "qlike"):
            delta = losses[model][metric] - losses[reference][metric]
            rows.append({
                "model": model, "reference": reference, "metric": metric,
                "blocks": len(delta), "mean_difference": delta.mean(),
                "hac_se": newey_west_se(delta),
            })
    return pd.DataFrame(rows)
