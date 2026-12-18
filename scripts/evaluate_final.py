"""One fixed-parameter evaluation of the approved 2016–2025 protocol."""

import argparse
from datetime import datetime, timezone
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import platform

import numpy as np
import pandas as pd
import torch

from scripts.rehearse_validation import PROTOCOL_HASH, checked_bytes
from src.data import ROOT, HORIZON, forecast_calendar, save_bytes
from src.evaluation import COMPARISONS, HAC_LAGS, paired_differences
from src.frozen import frozen_losses, load_network


FINAL = ROOT / "results/final_2016_2025"
REPORT = ROOT / "report"
MODELS = ("persistence", "har", "lstm", "cnn")


def checked_grid(daily):
    if (daily.shape != (13819, 50) or not daily.columns.is_unique or "market" not in daily
            or not daily.index.is_monotonic_increasing or not daily.index.is_unique
            or daily.index.hasnans or not np.isfinite(daily.to_numpy()).all()):
        raise ValueError("Invalid daily panel.")
    grid = forecast_calendar(daily.index)
    blocks = grid.loc[grid.split.eq("test")].reset_index(drop=True)
    if (len(blocks) != 502 or blocks.target_start.min() != pd.Timestamp("2016-01-06")
            or blocks.target_end.max() != pd.Timestamp("2025-12-29")):
        raise ValueError("Unexpected final calendar.")
    pos = daily.index.get_indexer(blocks.forecast_date)
    if (np.any(np.diff(pos) != HORIZON) or np.any(pos < 65)
            or not np.array_equal(daily.index[pos + 1], blocks.target_start)
            or not np.array_equal(daily.index[pos + HORIZON], blocks.target_end)):
        raise ValueError("Misaligned forecast, history or target.")
    return blocks


def preflight(root):
    protocol = json.loads(checked_bytes((REPORT / "frozen_protocol.json").read_bytes(),
                                        PROTOCOL_HASH, "Frozen protocol"))
    rules = protocol["evaluation"]
    if (torch.__version__ != protocol["torch"] or rules["refit"]
            or rules["standard_error"]["lags"] != HAC_LAGS
            or [list(c) for c in COMPARISONS] != rules["comparisons_model_minus_reference"]
            or rules["horizon_sessions"] != HORIZON):
        raise ValueError("Evaluation settings differ from the frozen protocol.")
    raw = (root / "data/processed/daily_returns.csv").read_bytes()
    if sha256(raw).hexdigest() != protocol["data_sha256"]:
        raise ValueError("Processed data SHA-256 mismatch.")
    daily = pd.read_csv(BytesIO(raw), index_col="date", parse_dates=["date"])
    blocks = checked_grid(daily)
    calendar = pd.read_csv(root / "data/processed/blocks.csv",
                           parse_dates=["forecast_date", "target_start", "target_end"])
    pd.testing.assert_frame_equal(blocks, calendar.loc[calendar.split.eq("test")].reset_index(drop=True))
    for name, spec in protocol["models"].items():
        for checkpoint in spec["checkpoints"]:
            load_network(root, name, spec, checkpoint)
    print("Preflight passed. Frozen data, six checkpoints, 502 dates and 49 industries.")
    return protocol, daily, blocks


def summarize(losses, scores):
    """Preserve between-seed SD and time-series uncertainty as separate quantities."""
    keys = {(name, seed) for name in ("lstm", "cnn") for seed in range(3)}
    if set(scores.index) != keys or len(scores) != 6 or set(losses) != set(MODELS):
        raise ValueError("Unexpected models or missing seeds.")
    means = pd.DataFrame({name: losses[name].mean() for name in MODELS}).T.rename_axis("model")
    grouped = scores.groupby("model")
    np.testing.assert_allclose(means.loc[["cnn", "lstm"]], grouped.mean(), atol=1e-12, rtol=0)
    summary = means.join(grouped.std(ddof=1).add_suffix("_sd"))
    pairs = paired_differences(losses)
    blocks = pd.concat({name: losses[name] for name in MODELS}, axis=1)
    blocks.columns = ["_".join(key) for key in blocks.columns]
    if blocks.shape != (502, 8) or len(pairs) != 8 or not np.isfinite(blocks.to_numpy()).all():
        raise ValueError("Incomplete block or comparison table.")
    return {"summary": summary.reset_index(), "seed_scores": scores.reset_index(),
            "blocks": blocks.reset_index(), "comparisons": pairs}


def evaluate(root, *, run=False):
    if run and (FINAL.exists() or any(REPORT.glob("test_*.csv")) or (REPORT / "test_manifest.json").exists()):
        raise FileExistsError("Final evaluation already started or archived. Use the saved results.")
    torch.set_num_threads(min(4, torch.get_num_threads()))
    protocol, daily, grid = preflight(root)
    if not run:
        return
    # Reserve the run atomically before forecasting. A failed run also keeps the lock.
    FINAL.mkdir(parents=True, exist_ok=False)
    started = datetime.now(timezone.utc).isoformat()
    archive = {}
    losses, scores, _ = frozen_losses(daily, grid, protocol, root, archive=archive)
    with (FINAL / "predictions.npz").open("xb") as file:
        np.savez_compressed(file, **archive)
    tables = summarize(losses, scores)
    tables["calendar"] = grid
    hashes = {}
    for key, frame in tables.items():
        name = f"test_{key}.csv"
        content = frame.to_csv(index=False, lineterminator="\n").encode()
        save_bytes(FINAL / name, content)
        hashes[name] = sha256(content).hexdigest()
    sources = ["scripts/evaluate_final.py", "scripts/rehearse_validation.py", "src/baselines.py",
               "src/data.py", "src/dataset.py", "src/evaluation.py", "src/frozen.py",
               "src/models.py", "src/train.py"]
    manifest = {
        "status": "evaluated_once", "group_approval_reported": "2026-12-16",
        "explicit_authorization": "2026-12-16", "started_utc": started,
        "protocol_sha256_lf": PROTOCOL_HASH, "processed_data_sha256": protocol["data_sha256"],
        "checkpoint_hashes_verified": 6, "refit": False, "selection_on_test": False,
        "forecast_blocks": len(grid), "industries": 49, "seeds": protocol["seeds"],
        "first_forecast": str(grid.forecast_date.iloc[0].date()),
        "last_forecast": str(grid.forecast_date.iloc[-1].date()),
        "first_target": str(grid.target_start.iloc[0].date()),
        "last_target": str(grid.target_end.iloc[-1].date()),
        "versions": {"python": platform.python_version(), "torch": torch.__version__,
                     "numpy": np.__version__, "pandas": pd.__version__}, "threads": torch.get_num_threads(),
        "target_precision": "Original scoring pipeline: float64 benchmarks, float32 then float64 networks",
        "predictions_sha256_local": sha256((FINAL / "predictions.npz").read_bytes()).hexdigest(),
        "tables_sha256_lf": hashes,
        "code_sha256_lf": {f: sha256((ROOT / f).read_bytes().replace(b"\r\n", b"\n")).hexdigest()
                            for f in sources},
    }
    save_bytes(FINAL / "test_manifest.json", (json.dumps(manifest, indent=2) + "\n").encode())
    for name in [*hashes, "test_manifest.json"]:
        save_bytes(REPORT / name, (FINAL / name).read_bytes())
    print(tables["summary"].to_string(index=False))
    print(tables["comparisons"].to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--asset-root", type=Path, default=ROOT)
    parser.add_argument("--run-once", action="store_true", help="Execute only after explicit approval.")
    args = parser.parse_args()
    evaluate(args.asset_root.resolve(strict=True), run=args.run_once)
