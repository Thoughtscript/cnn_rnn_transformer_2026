"""Shared deterministic training loop with validation-based checkpoint selection."""
from copy import deepcopy

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


def fit(model, x_train, y_train, x_val, y_val, *, classification=False, epochs=20):
    torch.manual_seed(42)
    x_train = torch.as_tensor(x_train, dtype=torch.float32)
    y_type = torch.long if classification else torch.float32
    y_train = torch.as_tensor(y_train, dtype=y_type)
    x_val = torch.as_tensor(x_val, dtype=torch.float32)
    y_val = torch.as_tensor(y_val, dtype=y_type)
    loader = DataLoader(TensorDataset(x_train, y_train), batch_size=64, shuffle=True,
                        generator=torch.Generator().manual_seed(42))
    loss_fn = nn.CrossEntropyLoss() if classification else nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.003)
    best_loss = float("inf")
    best_state = None
    for _ in range(epochs):
        model.train()
        for x_batch, y_batch in loader:
            optimizer.zero_grad()
            loss = loss_fn(model(x_batch), y_batch)
            loss.backward()
            optimizer.step()
        model.eval()
        with torch.no_grad():
            val_loss = loss_fn(model(x_val), y_val).item()
        if val_loss < best_loss:
            best_loss = val_loss
            best_state = deepcopy(model.state_dict())
    model.load_state_dict(best_state)
    return model


def predict(model, x):
    model.eval()
    with torch.no_grad():
        return model(torch.as_tensor(np.asarray(x), dtype=torch.float32)).numpy()
