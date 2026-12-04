"""Tasks, models and how runs are split into train and test.

TASKS
  detect           healthy vs mass added, BURST-RANDOM runs only (5 vs 27),
                   so excitation type cannot give the answer away
  locate           where is the mass: CTE / RLE / TLE (27 mass runs)
  locate_new_mass  same, but tested on a mass level the model never saw:
                   train on two of the three masses at each location, test
                   on the third
  all_runs         healthy / CTE / RLE / TLE on all 48 runs, for reference
                   only: its healthy class mixes sweep and burst excitation

MODELS
  pca_logreg    FRF curves -> PCA (5 components) -> logistic regression
  freq_logreg   the 8 natural frequencies -> logistic regression
  modal_logreg  natural frequencies + mode shapes -> logistic regression
  gat           FRF curves on the sensor graph -> graph attention network
  gat_modal     the same GAT, but each sensor's input is its 8 mode-shape
                values plus the run's 8 natural frequencies (16 numbers),
                standardised with training-run statistics only

All settings are fixed in advance. There is no tuning loop.
"""
from __future__ import annotations

import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from typing import Callable

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .train import TrainConfig, fit_gat, predict_gat

MODELS = ("pca_logreg", "freq_logreg", "modal_logreg", "gat", "gat_modal")
TASKS = ("detect", "locate", "locate_new_mass", "all_runs")


@dataclass
class TaskData:
    name: str
    runs: np.ndarray            # indices into the full dataset
    y: np.ndarray
    class_names: list[str]
    splits: list[tuple[int, int, np.ndarray, np.ndarray]]   # (repeat, fold, train, test) positions in `runs`


def mass_level(labels: np.ndarray, masses: np.ndarray) -> np.ndarray:
    """0 = lightest, 1 = middle, 2 = heaviest mass used at that location."""
    level = np.zeros(len(labels), int)
    for c in np.unique(labels):
        options = sorted(set(masses[labels == c]))
        level[labels == c] = [options.index(m) for m in masses[labels == c]]
    return level


def make_task(name: str, labels: np.ndarray, burst: np.ndarray, masses: np.ndarray,
              repeats: int = 10, seed: int = 0) -> TaskData:
    def repeated(y, k):
        cv = RepeatedStratifiedKFold(n_splits=k, n_repeats=repeats, random_state=seed)
        return [(i // k, i % k, tr, te) for i, (tr, te) in enumerate(cv.split(np.zeros(len(y)), y))]

    if name == "detect":
        runs = np.nonzero(burst)[0]
        y = (labels[runs] != 0).astype(int)
        return TaskData(name, runs, y, ["Healthy", "Mass added"], repeated(y, 5))
    if name in ("locate", "locate_new_mass"):
        runs = np.nonzero(labels > 0)[0]
        y = labels[runs] - 1
        names = ["CTE", "RLE", "TLE"]
        if name == "locate":
            return TaskData(name, runs, y, names, repeated(y, 3))
        level = mass_level(y, masses[runs])
        splits = [(0, lv, np.nonzero(level != lv)[0], np.nonzero(level == lv)[0]) for lv in range(3)]
        return TaskData(name, runs, y, names, splits)
    if name == "all_runs":
        runs = np.arange(len(labels))
        y = labels.copy()
        return TaskData(name, runs, y, ["Healthy", "CTE", "RLE", "TLE"], repeated(y, 6))
    raise ValueError(name)


def _sklearn_model(name: str):
    if name == "pca_logreg":
        return make_pipeline(StandardScaler(), PCA(n_components=5),
                             LogisticRegression(max_iter=5000, class_weight="balanced"))
    if name == "freq_logreg":
        return make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=5000, class_weight="balanced"))
    if name == "modal_logreg":
        return make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=5000, class_weight="balanced"))
    raise ValueError(name)


def _inputs(name: str, curves, modal) -> np.ndarray:
    if name == "pca_logreg":
        return curves.reshape(len(curves), -1)
    if name == "freq_logreg":
        return modal.table(use_shapes=False)
    if name == "modal_logreg":
        return modal.table(use_shapes=True)
    if name == "gat_modal":
        return node_modal_features(modal)
    return curves


def node_modal_features(modal) -> np.ndarray:
    """(runs, sensors, 16): each sensor's response at the 8 modes, plus the
    run's 8 natural frequencies repeated on every sensor."""
    shapes = modal.shapes.transpose(0, 2, 1)                       # (runs, sensors, 8)
    freqs = np.repeat(modal.freqs[:, None, :], shapes.shape[1], 1)  # (runs, sensors, 8)
    return np.concatenate([shapes, freqs], axis=-1).astype(np.float32)


def standardise_on_train(x: np.ndarray, tr: np.ndarray) -> np.ndarray:
    """Scale each feature with the mean and std of the TRAINING runs only."""
    mu = x[tr].mean(axis=(0, 1), keepdims=True)
    sd = x[tr].std(axis=(0, 1), keepdims=True) + 1e-8
    return ((x - mu) / sd).astype(np.float32)


def _gat_job(job):
    """One GAT fit, in a worker process (one CPU thread each)."""
    import torch
    torch.set_num_threads(1)
    x, y, tr, te, mask, n_classes, seed, scale = job
    if scale:
        x = standardise_on_train(x, tr)
    model, _ = fit_gat(x[tr], y[tr], mask, n_classes, TrainConfig(seed=seed))
    return predict_gat(model, x[te])


def run_task(task: TaskData, models, curves, modal, mask, files, jobs: int = 1,
             log: Callable[[str], None] = print) -> pd.DataFrame:
    rows = []
    for name in models:
        t0 = time.time()
        x = _inputs(name, curves, modal)[task.runs]
        n_classes = len(task.class_names)
        if name.startswith("gat"):
            work = [(x, task.y, tr, te, mask, n_classes, 1000 * rep + fold, name == "gat_modal")
                    for rep, fold, tr, te in task.splits]
            if jobs > 1:
                with ProcessPoolExecutor(max_workers=jobs) as pool:
                    preds = list(pool.map(_gat_job, work))
            else:
                preds = [_gat_job(w) for w in work]
        else:
            preds = [_sklearn_model(name).fit(x[tr], task.y[tr]).predict(x[te])
                     for _, _, tr, te in task.splits]

        for (rep, fold, _, te), pred in zip(task.splits, preds):
            for pos, p in zip(te, pred):
                run = task.runs[pos]
                rows.append({"task": task.name, "model": name, "repeat": rep, "fold": fold,
                             "run": int(run), "file": files[run],
                             "y_true": int(task.y[pos]), "y_pred": int(p)})
        log(f"  {task.name:16s} {name:13s} {len(task.splits)} splits  {time.time() - t0:.0f}s")
    return pd.DataFrame(rows)
