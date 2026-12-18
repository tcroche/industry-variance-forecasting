"""Inference with the recorded parameters. No optimizer or parameter fitting."""

from hashlib import sha256
from io import BytesIO

import numpy as np
import pandas as pd
import torch

from src.baselines import baseline_arrays, losses_by_block
from src.dataset import VolatilityDataset
from src.models import CNNRegressor, LSTMRegressor
from src.train import predict


NETWORKS = {"lstm": LSTMRegressor, "cnn": CNNRegressor}


def load_network(root, name, model_spec, checkpoint):
    """Check the exact bytes that will be deserialized, including scaling metadata."""
    path = (root / checkpoint["file"]).resolve(strict=True)
    if not path.is_relative_to(root.resolve() / "results") or path.suffix != ".pt":
        raise ValueError("Expected a checkpoint under results/.")
    content = path.read_bytes()
    if sha256(content).hexdigest() != checkpoint["sha256"]:
        raise ValueError(f"Checkpoint SHA-256 mismatch for {path.name}.")
    state = torch.load(BytesIO(content), map_location="cpu", weights_only=True)
    expected = {"model": name, "inputs": model_spec["inputs"], "lookback": model_spec["lookback"],
                "seed": checkpoint["seed"], "epoch": checkpoint["epoch"]}
    if any(state[key] != value for key, value in expected.items()):
        raise ValueError(f"Checkpoint metadata mismatch for {path.name}.")
    for key in ("mean", "std"):
        value = state[key]
        if (value.shape != (4,) or not torch.isfinite(value).all()
                or value.tolist() != checkpoint["channel_" + key]):
            raise ValueError(f"Invalid scaling for {path.name}.")
    if (state["std"] <= 0).any():
        raise ValueError("Standard deviations must be positive.")
    network = NETWORKS[name](4)
    network.load_state_dict(state["weights"], strict=True)
    if sum(p.numel() for p in network.parameters()) != model_spec["parameters"]:
        raise ValueError("Unexpected parameter count.")
    return network, state["mean"], state["std"]


def score(target, prediction, dates):
    """One finite prediction per block and industry, retaining forecast dates."""
    if (target.shape != prediction.shape or target.ndim != 2 or len(dates) != len(target)
            or not np.isfinite(prediction).all() or not np.isfinite(target).all()):
        raise ValueError("Incomplete or non-finite forecast grid.")
    losses = losses_by_block(target, prediction).set_index(dates)
    if not np.isfinite(losses.to_numpy()).all():
        raise ValueError("Non-finite losses.")
    return losses


def average_losses(tables, seeds):
    if set(tables) != set(seeds) or not seeds:
        raise ValueError("One loss table per seed is required.")
    dates = tables[seeds[0]].index
    if (not dates.is_unique or not dates.is_monotonic_increasing
            or any(not table.index.equals(dates) for table in tables.values())):
        raise ValueError("Seed calendars must match and be strictly increasing.")
    return sum(tables.values()) / len(seeds)


@torch.inference_mode()
def frozen_losses(daily, blocks, protocol, root, *, archive=None):
    """Score an already checked grid, preserving the original numerical conventions."""
    dates = pd.DatetimeIndex(blocks.forecast_date)
    features, target = baseline_arrays(daily.drop(columns="market"), blocks)
    beta = np.asarray(protocol["har"]["coefficients_intercept_first"])
    forecasts = {"persistence": features[:, :, 0], "har": beta[0] + features @ beta[1:]}
    losses = {name: score(target, values, dates) for name, values in forecasts.items()}
    if archive is not None:
        archive.update(forecasts, target=target, dates=np.asarray(dates.strftime("%Y-%m-%d"), dtype=str),
                       industries=np.asarray(daily.drop(columns="market").columns, dtype=str))
    dataset = VolatilityDataset(daily, blocks, 66, "market")
    # The archived neural losses used float32 targets converted back to float64.
    neural_target = dataset.targets.double().numpy()
    np.testing.assert_array_equal(neural_target, target.astype(np.float32))
    seeds = protocol["seeds"]
    by_seed = {}
    rounding_effects = []
    for name in NETWORKS:
        spec = protocol["models"][name]
        checkpoints = spec["checkpoints"]
        if (spec["inputs"], spec["lookback"]) != ("market", 66) or (
            sorted(c["seed"] for c in checkpoints) != seeds
        ):
            raise ValueError("Expected both market models with all recorded seeds.")
        tables = {}
        for checkpoint in checkpoints:
            network, mean, std = load_network(root, name, spec, checkpoint)
            x, _ = dataset.tensors(mean, std)
            if x.shape != (target.size, 66, 4) or not torch.isfinite(x).all():
                raise ValueError("Incomplete or non-finite input tensor.")
            predictions = predict(network, x, protocol["extended"]["batch_size"])
            if predictions.shape != (target.size,):
                raise ValueError("Expected one scalar per block and industry.")
            values = predictions.double().numpy().reshape(target.shape)
            seed = checkpoint["seed"]
            tables[seed] = score(neural_target, values, dates)
            if archive is not None:
                archive[f"{name}_{seed}"] = values
            by_seed[name, seed] = tables[seed].mean()
            # The precision diagnostic belongs to the development rehearsal only.
            if archive is None:
                full_precision = score(target, values, dates).mean()
                rounding_effects.append((full_precision - by_seed[name, seed]).abs())
        losses[name] = average_losses(tables, seeds)
    scores = pd.DataFrame(by_seed).T.rename_axis(["model", "seed"])
    return losses, scores, pd.DataFrame(rounding_effects).max() if rounding_effects else None
