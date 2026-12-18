"""Verify validation checkpoints and freeze the comparison before the held-out study."""

import argparse
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from scripts.check_budget import BASE, DESIGN, EXTENDED, check_prefix, needs_replay
from scripts.run_experiments import MODELS, SEEDS
from scripts.summarize_validation import KEY, METRICS
from src.baselines import HAR_WINDOWS, losses_by_block, validation_losses
from src.data import HORIZON, PROCESSED, ROOT, SAMPLE_END, TEST_START, load_development_data, save_bytes
from src.dataset import development_tensors
from src.evaluation import COMPARISONS, HAC_LAGS, paired_differences
from src.train import predict


def select_models(pairs):
    """Compare means of the same three seeds, never a single best seed."""
    expected = {(model, mode, length, seed) for model in MODELS
                for mode, length in DESIGN for seed in SEEDS}
    actual = set(pairs[KEY].itertuples(index=False, name=None))
    if actual != expected or len(pairs) != len(expected):
        raise ValueError("Require one paired run per configuration and seed.")
    if not np.isfinite(pairs[["mse_log_rv_24", "qlike_24"]]).all().all():
        raise ValueError("Each seed needs finite validation scores.")

    groups = pairs.groupby(["model", "inputs", "lookback"], as_index=False)
    scores = groups.agg(mse=("mse_log_rv_24", "mean"), parameters=("parameters", "first"))
    ranked = scores.sort_values(["model", "mse", "parameters", "lookback", "inputs"])
    return ranked.drop_duplicates("model").set_index("model")


def verify_trials(folder, pairs, selected, daily, calendar):
    """Reproduce every score. Keep block losses for the two selected architectures."""
    dates = pd.DatetimeIndex(calendar.loc[calendar.split == "validation", "forecast_date"])
    selected_losses = {}
    checkpoints = {}
    trajectories = []
    for (mode, length), group in pairs.groupby(["inputs", "lookback"]):
        _, (x, y), mean, std = development_tensors(daily, calendar, length, mode)
        target = y.double().numpy().reshape(len(dates), -1)
        for row in group.itertuples():
            original = ROOT / "results" / "validation" / row.source
            directory = folder / str(length) if row.replayed else original
            label = f"{row.model}_{mode}_{row.seed}"
            if row.replayed != needs_replay(row.epochs_12, row.best_epoch_12):
                raise ValueError(f"Incorrect stopping decision for {label}.")
            history_path = directory / f"{label}_history.csv"
            if row.replayed:
                check_prefix(original / history_path.name, history_path)
            history = pd.read_csv(history_path)
            if len(history) != row.epochs_24 or history.validation_mse.idxmin() + 1 != row.best_epoch_24:
                raise ValueError(f"Incorrect best epoch for {label}.")
            if row.replayed:
                trajectories.append(history.assign(model=row.model, inputs=mode, lookback=length,
                                                   seed=row.seed))
            path = directory / f"{label}.pt"
            state = torch.load(path, map_location="cpu", weights_only=True)
            spec = (state["model"], state["inputs"], state["lookback"], state["seed"], state["epoch"])
            if spec != (row.model, mode, length, row.seed, row.best_epoch_24):
                raise ValueError(f"Wrong checkpoint for {label}.")
            torch.testing.assert_close(mean, state["mean"])
            torch.testing.assert_close(std, state["std"])
            model = MODELS[row.model](x.shape[-1])
            model.load_state_dict(state["weights"])
            prediction = predict(model, x, EXTENDED.batch_size).double().numpy().reshape(target.shape)
            losses = losses_by_block(target, prediction).set_index(dates)
            np.testing.assert_allclose(losses.mean(), [row.mse_log_rv_24, row.qlike_24], rtol=1e-7)
            recorded = pd.read_csv(directory / f"{label}_losses.csv", index_col=0, parse_dates=[0])
            pd.testing.assert_frame_equal(losses, recorded, rtol=1e-7, atol=1e-10)
            choice = selected.loc[row.model]
            if (mode, length) == (choice.inputs, choice.lookback):
                selected_losses.setdefault(row.model, []).append(losses)
                checkpoints.setdefault(row.model, []).append({
                    "seed": row.seed, "epoch": row.best_epoch_24,
                    "file": path.relative_to(ROOT).as_posix(), "sha256": sha256(path.read_bytes()).hexdigest(),
                    "channel_mean": mean.tolist(), "channel_std": std.tolist(),
                })
    averaged = {name: sum(tables) / len(tables) for name, tables in selected_losses.items()}
    if trajectories:
        histories = pd.concat(trajectories, ignore_index=True)
    else:
        histories = pd.DataFrame(columns=["epoch", "train_mse", "validation_mse", *KEY])
    return averaged, checkpoints, histories


def freeze(folder):
    folder = folder.resolve()
    torch.set_num_threads(min(4, torch.get_num_threads()))
    record = json.loads((folder / "protocol.json").read_text())
    if record["original"] != asdict(BASE) or record["extended"] != asdict(EXTENDED):
        raise ValueError("Training settings differ from the budget experiment.")
    if record["data_sha256"] != sha256((PROCESSED / "daily_returns.csv").read_bytes()).hexdigest():
        raise ValueError("The processed dataset has changed.")
    pairs = pd.read_csv(folder / "pairs.csv", float_precision="round_trip")
    selected = select_models(pairs)
    daily, calendar = load_development_data()
    neural_losses, states, histories = verify_trials(folder, pairs, selected, daily, calendar)
    losses, coefficients = validation_losses(daily.drop(columns="market"), calendar)
    losses.update(neural_losses)
    differences = paired_differences(losses)
    blocks = pd.concat(losses, axis=1)
    blocks.columns = ["_".join(column) for column in blocks.columns]

    record["models"] = {
        name: {"inputs": row.inputs, "lookback": int(row.lookback),
               "parameters": int(row.parameters), "checkpoints": states[name]}
        for name, row in selected.iterrows()
    }
    record["har"] = {"windows": HAR_WINDOWS, "coefficients_intercept_first": coefficients.tolist()}
    record["evaluation"] = {
        "status": "frozen_for_review", "test_start": TEST_START, "test_end": SAMPLE_END,
        "horizon_sessions": HORIZON, "refit": False,
        "primary_metric": "mse_log_rv", "secondary_metric": "qlike",
        "validation_blocks": len(blocks), "industries": daily.shape[1] - 1,
        "weight_selection": "First minimum validation MSE per seed, patience 3, cap 24",
        "persistence": "previous five-session realized variance",
        "metrics": METRICS, "variance_forecast": "exp(predicted log RV)",
        "aggregation": "Average losses over industries, then seeds within each block, then blocks.",
        "comparisons_model_minus_reference": COMPARISONS,
        "standard_error": {"method": "Newey-West", "weights": "Bartlett",
                           "lags": HAC_LAGS, "finite_sample_correction": False},
    }
    output = folder / "review"
    output.mkdir(exist_ok=True)
    tables = {"budget": pairs, "trajectories": histories, "blocks": blocks.reset_index(),
              "comparisons": differences}
    for name, table in tables.items():
        csv = table.to_csv(index=False, float_format="%.12g", lineterminator="\n")
        save_bytes(output / f"validation_{name}.csv", csv.encode())
    save_bytes(output / "frozen_protocol.json", (json.dumps(record, indent=2) + "\n").encode())
    print(selected.to_string())
    print(differences.to_string(index=False))
    print(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="Completed budget run under results/budget")
    freeze(parser.parse_args().folder)
