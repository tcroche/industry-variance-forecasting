"""PyTorch input for one industry at one forecast date (Lab 2, part 1)."""

import numpy as np
import torch
from torch.utils.data import Dataset

from src.data import HORIZON, MAX_LOOKBACK, TEST_START, VALIDATION_START, log_realized_variance


class VolatilityDataset(Dataset):
    """Raw inputs with shape (lookback, channels), plus one scalar log variance."""

    def __init__(self, daily, calendar, lookback=66, inputs="signed"):
        if inputs not in {"squared", "signed", "market_masked", "market"}:
            raise ValueError("Choose squared, signed, market_masked or market inputs.")
        if not 1 <= lookback <= MAX_LOOKBACK:
            raise ValueError(f"Lookback must be between 1 and {MAX_LOOKBACK}.")

        sectors = daily.drop(columns="market")
        self.starts = daily.index.get_indexer(calendar["target_start"])
        if np.any(self.starts < lookback):
            raise ValueError("Missing target date or insufficient history.")
        targets = log_realized_variance(sectors, self.starts + HORIZON, HORIZON)
        self.targets = torch.tensor(targets, dtype=torch.float32)
        r = torch.tensor(sectors.to_numpy(), dtype=torch.float32)
        channels = [r.square()]
        if inputs != "squared":
            channels.insert(0, r)
        if inputs in {"market", "market_masked"}:
            market = torch.tensor(daily["market"].to_numpy(), dtype=torch.float32)
            market = market[:, None].expand_as(r)
            channels.extend([market, market.square()])
        self.features = torch.stack(channels, dim=-1)
        # A view indexed by first day, sector, time step, then channel.
        self.windows = self.features.unfold(0, lookback, 1).transpose(-1, -2)
        self.lookback = lookback
        self.inputs = inputs

    def __len__(self):
        return self.targets.numel()

    def __getitem__(self, index):
        block, sector = divmod(index, self.targets.shape[1])
        first = self.starts[block] - self.lookback
        x = self.windows[first, sector]
        if self.inputs == "market_masked":
            x = x.clone()
            x[:, 2:] = 0
        return x, self.targets[block, sector]

    def tensors(self, mean, std):
        """Materialize standardized examples once, in block-major order."""
        windows = self.windows[self.starts - self.lookback].flatten(0, 1)
        x = (windows - mean) / std
        if self.inputs == "squared":
            # Mask the sign channel so both runs use identical layers and initial weights.
            x = torch.nn.functional.pad(x, (1, 0))
        elif self.inputs == "market_masked":
            # Keep the same four-channel initialization as the market experiment.
            x[..., 2:] = 0
        return x, self.targets.flatten()


def development_tensors(daily, calendar, lookback, inputs):
    """Fit the channel statistics once per training day and sector, before windowing."""
    train_dates = calendar.loc[calendar["split"] == "train"]
    val_dates = calendar.loc[calendar["split"] == "validation"]
    if train_dates.empty or val_dates.empty or len(train_dates) + len(val_dates) != len(calendar):
        raise ValueError("Both training and validation blocks are required, with no test blocks.")
    if train_dates["target_end"].max() >= np.datetime64(VALIDATION_START) or (
        val_dates["target_end"].max() >= np.datetime64(TEST_START)
    ):
        raise ValueError("Training or validation includes a future split.")

    train = VolatilityDataset(daily, train_dates, lookback, inputs)
    validation = VolatilityDataset(daily, val_dates, lookback, inputs)
    observed = train.features[:train.starts.max()]
    std, mean = torch.std_mean(observed, dim=(0, 1), correction=0)
    if not torch.isfinite(std).all() or (std <= 0).any():
        raise ValueError("Each input channel needs finite, nonzero training variance.")
    return train.tensors(mean, std), validation.tensors(mean, std), mean, std
