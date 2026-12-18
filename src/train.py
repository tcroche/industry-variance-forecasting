"""Shared validation protocol for the two neural regressors."""

from copy import deepcopy
from dataclasses import dataclass

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


@dataclass(frozen=True)
class TrainingConfig:
    batch_size: int = 512
    learning_rate: float = 0.003
    max_epochs: int = 12
    patience: int = 3
    clip_norm: float = 1.0


@torch.no_grad()
def predict(model, x, batch_size):
    model.eval()
    return torch.cat([model(batch) for batch in x.split(batch_size)])


def fit(model_class, train, validation, seed, config):
    """Select the earliest epoch with minimum validation MSE and restore it."""
    if config.max_epochs < 1 or config.patience < 1:
        raise ValueError("Both max_epochs and patience must be positive.")
    torch.manual_seed(seed)
    x_train, y_train = train
    x_val, y_val = validation
    model = model_class(x_train.shape[-1])
    # Start near the pooled training mean, in the original log-variance units.
    nn.init.constant_(model.head.bias, y_train.mean().item())
    generator = torch.Generator().manual_seed(seed)
    batches = DataLoader(TensorDataset(x_train, y_train), batch_size=config.batch_size,
                         shuffle=True, generator=generator)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate)
    criterion = nn.MSELoss()
    history = []
    best_loss = float("inf")
    best_epoch = 0
    for epoch in range(1, config.max_epochs + 1):
        model.train()
        total = 0.0
        for x, y in batches:
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(x), y)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), config.clip_norm, error_if_nonfinite=True)
            optimizer.step()
            total += loss.item() * len(y)

        prediction = predict(model, x_val, config.batch_size)
        val_loss = criterion(prediction, y_val)
        if not torch.isfinite(val_loss):
            raise FloatingPointError("Non-finite validation loss.")
        history.append({"epoch": epoch, "train_mse": total / len(y_train),
                        "validation_mse": val_loss.item()})
        if val_loss.item() < best_loss:
            best_loss = val_loss.item()
            best_epoch = epoch
            best_state = deepcopy(model.state_dict())
        elif epoch - best_epoch >= config.patience:
            break

    model.load_state_dict(best_state)
    return model, history, best_epoch
