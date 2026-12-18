"""Reference forecasts on the same industry/date pairs as the networks."""

import numpy as np
import pandas as pd

from src.data import HORIZON, log_realized_variance

HAR_WINDOWS = (5, 22, 66)


def baseline_arrays(returns, calendar):
    """Output shapes: (blocks, industries, 3) and (blocks, industries)."""
    starts = returns.index.get_indexer(calendar["target_start"])
    past = [log_realized_variance(returns, starts, window) for window in HAR_WINDOWS]
    target = log_realized_variance(returns, starts + HORIZON, HORIZON)
    return np.stack(past, axis=-1), target


def fit_har(features, target):
    """One common linear model with intercept, fitted by least squares."""
    x = features.reshape(-1, len(HAR_WINDOWS))
    design = np.column_stack([np.ones(len(x)), x])
    coefficients, _, _, _ = np.linalg.lstsq(design, target.ravel(), rcond=None)
    return coefficients


def losses_by_block(target, prediction):
    """First average across industries. Inputs are natural log variances."""
    if target.shape != prediction.shape or target.ndim != 2:
        raise ValueError("Expected matching (blocks, industries) arrays.")
    error = target - prediction
    # F = exp(prediction), so RV / F = exp(error).
    return pd.DataFrame({
        "mse_log_rv": np.mean(error ** 2, axis=1),
        "qlike": np.mean(np.expm1(error) - error, axis=1),
    })


def validation_losses(returns, calendar):
    """Block-level validation losses and the training-only HAR coefficients."""
    if set(calendar["split"]) != {"train", "validation"}:
        raise ValueError("Expected training and validation periods only.")
    features, target = baseline_arrays(returns, calendar)
    train = calendar["split"].eq("train").to_numpy()
    validation = calendar["split"].eq("validation").to_numpy()
    coefficients = fit_har(features[train], target[train])
    x = features[validation]
    forecasts = {
        "persistence": x[:, :, 0],
        "har": coefficients[0] + x @ coefficients[1:],
    }
    dates = pd.DatetimeIndex(calendar.loc[validation, "forecast_date"])
    losses = {}
    for name, prediction in forecasts.items():
        losses[name] = losses_by_block(target[validation], prediction).set_index(dates)
    return losses, coefficients


def validation_scores(returns, calendar):
    losses, _ = validation_losses(returns, calendar)
    scores = {name: table.mean() for name, table in losses.items()}
    return pd.DataFrame(scores).T.rename_axis("model")
