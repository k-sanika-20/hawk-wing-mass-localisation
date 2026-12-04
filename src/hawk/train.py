"""Train the GAT on one training set.

Fixed settings, chosen before looking at any test result, so there is no
tuning loop that could leak test runs into the model.

The best checkpoint is deep-copied (a plain state_dict() is a live
reference that keeps changing), training uses minibatches, and early
stopping watches a stratified validation split.
"""
from __future__ import annotations

import copy
import random
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.model_selection import train_test_split

from .models import SensorGAT


@dataclass(frozen=True)
class TrainConfig:
    hidden: int = 32
    heads: int = 4
    dropout: float = 0.3
    lr: float = 1e-3
    weight_decay: float = 1e-3
    epochs: int = 200
    batch_size: int = 8
    patience: int = 30
    val_frac: float = 0.2
    noise: float = 0.05       # small Gaussian noise on inputs, as augmentation
    seed: int = 0


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def split_train_val(y: np.ndarray, frac: float, seed: int):
    idx = np.arange(len(y))
    counts = np.bincount(y)
    strat = y if counts[counts > 0].min() >= 2 else None
    return train_test_split(idx, test_size=frac, random_state=seed, stratify=strat)


def class_weights(y: np.ndarray, n_classes: int) -> torch.Tensor:
    counts = np.bincount(y, minlength=n_classes).clip(min=1)
    return torch.as_tensor(len(y) / (n_classes * counts), dtype=torch.float32)


def fit_gat(x: np.ndarray, y: np.ndarray, mask: np.ndarray, n_classes: int,
            cfg: TrainConfig = TrainConfig()) -> tuple[SensorGAT, list[float]]:
    set_seed(cfg.seed)
    tr, va = split_train_val(y, cfg.val_frac, cfg.seed)
    xt, yt = torch.as_tensor(x), torch.as_tensor(y).long()
    weights = class_weights(y[tr], n_classes)

    model = SensorGAT(x.shape[-1], mask, n_classes, cfg.hidden, cfg.heads, cfg.dropout)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)

    best_state, best_loss, stale, history = None, float("inf"), 0, []
    for _ in range(cfg.epochs):
        model.train()
        order = np.random.permutation(tr)
        for start in range(0, len(order), cfg.batch_size):
            b = order[start:start + cfg.batch_size]
            xb = xt[b] + cfg.noise * torch.randn_like(xt[b])
            loss = F.cross_entropy(model(xb)["logits"], yt[b], weight=weights)
            opt.zero_grad()
            loss.backward()
            opt.step()

        model.eval()
        with torch.no_grad():
            val_loss = F.cross_entropy(model(xt[va])["logits"], yt[va], weight=weights).item()
        history.append(val_loss)
        if val_loss < best_loss - 1e-4:
            best_loss, stale = val_loss, 0
            best_state = copy.deepcopy(model.state_dict())   # a real copy, not a reference
        else:
            stale += 1
            if stale >= cfg.patience:
                break

    model.load_state_dict(best_state)
    model.eval()
    return model, history


@torch.no_grad()
def predict_gat(model: SensorGAT, x: np.ndarray) -> np.ndarray:
    model.eval()
    return model(torch.as_tensor(x))["logits"].argmax(-1).numpy()
