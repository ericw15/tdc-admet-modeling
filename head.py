"""Supervised bottleneck features from the frozen embeddings (arm D).

A small MLP is trained on the task with a narrow layer before its output:

    embeddings -> 256 -> ReLU -> WIDTH -> ReLU -> 1

Its WIDTH-wide pre-activation layer is what CatBoost gets, alongside the standard
features. Pre-activation because ReLU would zero out half the coordinates, and a
tree does not need the nonlinearity.

Training-row features are generated out of fold, so no row's features were fit to
that row's own label. The valid split is never part of any fold, so it is used for
early stopping throughout.
"""
from __future__ import annotations

import numpy as np
import torch
from sklearn.impute import SimpleImputer
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from torch import nn

WIDTH = 32
FOLDS = 5
EPOCHS = 200
PATIENCE = 20
BATCH = 64
LR = 1e-3


class _Head(nn.Module):
    def __init__(self, d_in, width):
        super().__init__()
        self.body = nn.Sequential(nn.Linear(d_in, 256), nn.ReLU(), nn.Linear(256, width))
        self.out = nn.Linear(width, 1)

    def forward(self, x):
        z = self.body(x)
        return z, self.out(torch.relu(z)).squeeze(-1)


def _fit(Xfit, yfit, Xva, yva, binary, seed):
    torch.manual_seed(seed)
    model = _Head(Xfit.shape[1], WIDTH)
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    loss_fn = nn.BCEWithLogitsLoss() if binary else nn.MSELoss()
    Xf, yf = torch.from_numpy(Xfit), torch.from_numpy(yfit)
    Xv, yv = torch.from_numpy(Xva), torch.from_numpy(yva)
    best, best_state, bad = float("inf"), None, 0
    for epoch in range(EPOCHS):
        model.train()
        perm = torch.randperm(len(Xf))
        for i in range(0, len(perm), BATCH):
            idx = perm[i:i + BATCH]
            opt.zero_grad()
            loss_fn(model(Xf[idx])[1], yf[idx]).backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            v = loss_fn(model(Xv)[1], yv).item()
        if v < best - 1e-5:
            best, bad = v, 0
            best_state = {k: t.clone() for k, t in model.state_dict().items()}
        else:
            bad += 1
            if bad >= PATIENCE:
                break
    model.load_state_dict(best_state)
    model.epochs_run = epoch + 1
    return model.eval()


def _z(model, X):
    with torch.no_grad():
        return model(torch.from_numpy(X))[0].numpy().astype(np.float32)


def bottleneck(Etr, ytr, Eva, yva, Ete, binary, seed):
    """(n_tr, WIDTH), (n_va, WIDTH), (n_te, WIDTH) features; training rows are out-of-fold."""
    prep = make_pipeline(SimpleImputer(), StandardScaler()).fit(Etr)
    Atr, Ava, Ate = (prep.transform(E).astype(np.float32) for E in (Etr, Eva, Ete))
    ytr, yva = ytr.astype(np.float32), yva.astype(np.float32)
    if not binary:
        mu, sd = ytr.mean(), ytr.std() or 1.0
        ytr, yva = (ytr - mu) / sd, (yva - mu) / sd
    Btr = np.zeros((len(Atr), WIDTH), np.float32)
    for fit_idx, out_idx in KFold(FOLDS, shuffle=True, random_state=seed).split(Atr):
        Btr[out_idx] = _z(_fit(Atr[fit_idx], ytr[fit_idx], Ava, yva, binary, seed), Atr[out_idx])
    full = _fit(Atr, ytr, Ava, yva, binary, seed)
    return Btr, _z(full, Ava), _z(full, Ate)
