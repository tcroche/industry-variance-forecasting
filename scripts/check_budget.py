"""Compare the original 12-epoch ceiling with 24, holding patience and seeds fixed."""

import argparse
from dataclasses import asdict, replace
from datetime import datetime
from hashlib import sha256
import json
from pathlib import Path

import pandas as pd
import torch

from scripts.run_experiments import MODELS, SEEDS, train_trial
from scripts.summarize_validation import KEY, combine_trials, read_run
from src.data import PROCESSED, ROOT, load_development_data, save_bytes
from src.dataset import development_tensors
from src.train import TrainingConfig

BASE = TrainingConfig()
EXTENDED = replace(BASE, max_epochs=24)
DESIGN = (("squared", 66), ("signed", 22), ("signed", 66), ("signed", 132),
          ("market_masked", 66), ("market", 66))


def needs_replay(epochs, best_epoch):
    """Stopping for patience takes precedence even if it occurs at the cap."""
    return epochs == BASE.max_epochs and epochs - best_epoch < BASE.patience


def read_originals(directories, dates, digest):
    originals = []
    for path in directories:
        protocol, scores = read_run(path, dates)
        if (protocol["training"] != asdict(BASE) or protocol["data_sha256"] != digest
                or protocol["torch"] != str(torch.__version__) or protocol["seeds"] != list(SEEDS)):
            raise ValueError(f"{path.name} differs in settings, version, data or seeds.")
        originals.append(scores.assign(source=path.name))
    all_rows = pd.concat(originals, ignore_index=True)
    trials = combine_trials([all_rows.drop(columns="source")])
    sources = all_rows.drop_duplicates(KEY)[KEY + ["source"]]
    trials = trials.merge(sources, on=KEY, validate="one_to_one")
    actual = set(zip(trials.inputs, trials.lookback))
    if actual != set(DESIGN) or len(trials) != len(DESIGN) * len(SEEDS) * len(MODELS):
        raise ValueError("Provide the complete sign, history and market experiments.")
    return trials


def check_prefix(old_file, new_file):
    old = pd.read_csv(old_file)
    new = pd.read_csv(new_file)
    if len(old) != BASE.max_epochs or len(new) <= len(old):
        raise ValueError("Expected a complete initial trajectory and at least one extra epoch.")
    pd.testing.assert_frame_equal(old, new.iloc[:len(old)], check_exact=True)


def run(directories):
    torch.set_num_threads(min(4, torch.get_num_threads()))
    daily, calendar = load_development_data()
    dates = pd.DatetimeIndex(calendar.loc[calendar.split == "validation", "forecast_date"])
    digest = sha256((PROCESSED / "daily_returns.csv").read_bytes()).hexdigest()
    trials = read_originals(directories, dates, digest)
    sources = {p.name: p for p in directories}
    out = ROOT / "results" / "budget" / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    out.mkdir(parents=True)
    metadata = {
        "original": asdict(BASE), "extended": asdict(EXTENDED), "seeds": SEEDS,
        "torch": str(torch.__version__), "data_sha256": digest,
        "selection": "Minimum mean validation log-RV MSE over three seeds per architecture at cap 24",
        "tie_break": "Fewer parameters, then shorter history, then alphabetical input label",
    }
    save_bytes(out / "protocol.json", json.dumps(metadata, indent=2).encode())
    print(out, flush=True)
    rows = []
    for (mode, length), group in trials.groupby(["inputs", "lookback"]):
        tensors = None
        folder = out / str(length)
        folder.mkdir(exist_ok=True)
        for previous in group.to_dict("records"):
            replay = needs_replay(previous["epochs"], previous["best_epoch"])
            updated = previous
            if replay:
                if tensors is None:
                    tensors = development_tensors(daily, calendar, length, mode)
                name, seed = previous["model"], previous["seed"]
                updated = train_trial(name, mode, length, seed, EXTENDED, *tensors, dates, folder)
                history = f"{name}_{mode}_{seed}_history.csv"
                check_prefix(sources[previous["source"]] / history, folder / history)
                print(name, mode, length, seed, "prefix verified, best epoch",
                      updated["best_epoch"], "of", updated["epochs"], flush=True)
            row = {k: previous[k] for k in KEY + ["parameters", "source"]}
            row["replayed"] = replay
            for field in ("epochs", "best_epoch", "mse_log_rv", "qlike"):
                row[f"{field}_12"] = previous[field]
                row[f"{field}_24"] = updated[field]
            rows.append(row)
        del tensors

    paired = pd.DataFrame(rows).sort_values(KEY)
    save_bytes(out / "pairs.csv", paired.to_csv(index=False).encode())
    print(f"{len(paired)} paired fits, {paired.replayed.sum()} verified replays.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directories", type=Path, nargs="+", help="Original validation directories")
    run(parser.parse_args().directories)
