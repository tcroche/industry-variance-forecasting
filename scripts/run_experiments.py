"""Run a paired input ablation on validation only."""

import argparse
from dataclasses import asdict
from datetime import datetime
from hashlib import sha256
from io import BytesIO
import json

import pandas as pd
import torch

from src.baselines import losses_by_block
from src.data import PROCESSED, ROOT, load_development_data, save_bytes
from src.dataset import development_tensors
from src.models import CNNRegressor, LSTMRegressor
from src.train import TrainingConfig, fit, predict

SEEDS = (0, 1, 2)
MODELS = {"lstm": LSTMRegressor, "cnn": CNNRegressor}


def train_trial(name, mode, lookback, seed, config, train, validation,
                mean, std, val_dates, directory):
    """Fit a single seed and export the restored checkpoint and paired block losses."""
    shape = (len(val_dates), -1)
    target = validation[1].double().numpy().reshape(shape)
    label = f"{name}_{mode}_{seed}"
    model, history, epoch = fit(MODELS[name], train, validation, seed, config)
    predictions = predict(model, validation[0], config.batch_size)
    losses = losses_by_block(target, predictions.double().numpy().reshape(shape))
    losses.index = pd.DatetimeIndex(val_dates)
    save_bytes(directory / f"{label}_losses.csv", losses.to_csv().encode())
    history_csv = pd.DataFrame(history).to_csv(index=False)
    save_bytes(directory / f"{label}_history.csv", history_csv.encode())
    buffer = BytesIO()
    torch.save({"weights": model.state_dict(), "mean": mean, "std": std,
                "inputs": mode, "model": name, "lookback": int(lookback),
                "epoch": int(epoch), "seed": int(seed)}, buffer)
    save_bytes(directory / f"{label}.pt", buffer.getvalue())
    row = {
        "model": name, "inputs": mode, "lookback": lookback, "seed": seed,
        "parameters": sum(p.numel() for p in model.parameters()),
        "epochs": len(history), "best_epoch": epoch, **losses.mean().to_dict(),
    }
    return row


def run(lookback, inputs):
    if len(set(inputs)) != len(inputs):
        raise ValueError("List each input variant once to keep unique run names.")
    torch.set_num_threads(min(4, torch.get_num_threads()))
    daily, calendar = load_development_data()
    val_dates = calendar.loc[calendar["split"] == "validation", "forecast_date"]
    config = TrainingConfig()
    directory = ROOT / "results" / "validation" / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    directory.mkdir(parents=True)
    metadata = {
        "lookback": lookback, "inputs": inputs, "seeds": SEEDS,
        "training": asdict(config), "torch": str(torch.__version__),
        "data_sha256": sha256((PROCESSED / "daily_returns.csv").read_bytes()).hexdigest(),
        "selection": "minimum validation MSE on log RV",
    }
    save_bytes(directory / "protocol.json", json.dumps(metadata, indent=2).encode())
    print(directory, flush=True)
    rows = []
    for mode in inputs:
        train, validation, mean, std = development_tensors(daily, calendar, lookback, mode)
        for name in MODELS:
            for seed in SEEDS:
                row = train_trial(name, mode, lookback, seed, config, train, validation,
                                  mean, std, val_dates, directory)
                epoch = row["best_epoch"]
                rows.append(row)
                scores = pd.DataFrame(rows)
                save_bytes(directory / "runs.csv", scores.to_csv(index=False).encode())
                print(f"{name}_{mode}_{seed} epoch {epoch}/{row['epochs']}  "
                      f"MSE {row['mse_log_rv']:.6f}  QLIKE {row['qlike']:.6f}", flush=True)

    groups = scores.groupby(["model", "inputs", "lookback", "parameters"])
    summary = groups.agg(
        n=("seed", "size"), mse_mean=("mse_log_rv", "mean"), mse_std=("mse_log_rv", "std"),
        qlike_mean=("qlike", "mean"), qlike_std=("qlike", "std"),
    )
    save_bytes(directory / "summary.csv", summary.to_csv().encode())
    print(summary.to_string())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lookback", type=int, default=66, choices=[22, 66, 132])
    parser.add_argument("--inputs", nargs="+", choices=["squared", "signed", "market_masked", "market"],
                        default=["squared", "signed"])
    args = parser.parse_args()
    run(args.lookback, args.inputs)
