"""Sensor graph from sensor positions."""
from __future__ import annotations

import numpy as np


def knn_graph(coords: np.ndarray, k: int = 6) -> tuple[np.ndarray, np.ndarray]:
    """Symmetric k-nearest-neighbour graph.

    Returns
    -------
    mask : (N, N) bool, True where an edge exists (no self loops)
    weight : (N, N) float, exp(-d / median edge length) on edges, 0 elsewhere
    """
    c = (coords - coords.mean(0)) / (coords.std(0) + 1e-9)   # axes on one scale
    d = np.linalg.norm(c[:, None] - c[None], axis=-1)
    n = len(c)
    k = min(k, n - 1)
    nbrs = np.argsort(d, axis=1)[:, 1 : k + 1]
    mask = np.zeros((n, n), bool)
    mask[np.repeat(np.arange(n), k), nbrs.ravel()] = True
    mask |= mask.T
    scale = np.median(d[mask])
    weight = np.where(mask, np.exp(-d / scale), 0.0)
    return mask, weight

