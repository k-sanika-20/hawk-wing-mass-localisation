"""Turn each run into numbers a model can use.

Two kinds of input:

1. FRF curves (for the PCA baseline and the GAT)
   The measured FRF of every sensor, on a log scale, cut to 3-100 Hz
   (the wing modes live there, and coherence is poor below 5 Hz), averaged
   into 256 bins and standardised per run and sensor.

2. Modal features (the physics features)
   - natural frequencies: where the FRF peaks. Added mass lowers them,
     because w = sqrt(k / m).
   - mode shapes: how strongly each sensor responds at each peak. Mass
     changes the shape most near where it sits, so this says WHERE.

Nothing is fitted using labels. The reference modes come from the average
FRF of all runs, which uses no class information.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.signal import find_peaks

EPS = 1e-12
BAND = (3.0, 100.0)


def bin_average(x: np.ndarray, n_bins: int) -> np.ndarray:
    """Average consecutive points along the last axis down to n_bins."""
    width = x.shape[-1] // n_bins
    if width < 1:
        raise ValueError(f"cannot bin {x.shape[-1]} points into {n_bins}")
    x = x[..., : width * n_bins]
    return x.reshape(*x.shape[:-1], n_bins, width).mean(axis=-1)


def _band(freq: np.ndarray, band=BAND) -> np.ndarray:
    return (freq >= band[0]) & (freq <= band[1])


def frf_curves(frf: np.ndarray, freq: np.ndarray, n_bins: int = 256, band=BAND) -> np.ndarray:
    """(runs, sensors, n_bins) log-FRF, standardised per run and sensor."""
    x = np.log10(frf[..., _band(freq, band)] + EPS)
    x = bin_average(x, n_bins)
    x = (x - x.mean(-1, keepdims=True)) / (x.std(-1, keepdims=True) + 1e-8)
    return x.astype(np.float32)


def reference_modes(frf: np.ndarray, freq: np.ndarray, k: int = 8, band=BAND) -> np.ndarray:
    """The k strongest resonances in the average FRF of all runs (Hz, sorted)."""
    m = _band(freq, band)
    curve = np.log10(frf[..., m] + EPS).mean(axis=(0, 1))
    idx, props = find_peaks(curve, prominence=0.1, distance=16)   # peaks at least 0.5 Hz apart
    top = idx[np.argsort(props["prominences"])[::-1][:k]]
    return np.sort(freq[m][top])


@dataclass
class ModalFeatures:
    freqs: np.ndarray    # (runs, k) natural frequency of each mode in each run, Hz
    shapes: np.ndarray   # (runs, k, sensors) log response of each sensor at that mode

    def table(self, use_shapes: bool = True) -> np.ndarray:
        """Flat feature table, one row per run."""
        if not use_shapes:
            return self.freqs
        return np.concatenate([self.freqs, self.shapes.reshape(len(self.freqs), -1)], axis=1)


def modal_features(frf: np.ndarray, freq: np.ndarray, modes: np.ndarray,
                   window_hz: float = 1.5) -> ModalFeatures:
    """For each run and each reference mode, find the peak near the reference
    frequency and read every sensor's response there."""
    log_frf = np.log10(frf + EPS)                 # (runs, sensors, bins)
    mean_curve = log_frf.mean(axis=1)             # (runs, bins), sensor average
    runs, sensors = log_frf.shape[:2]
    freqs = np.zeros((runs, len(modes)))
    shapes = np.zeros((runs, len(modes), sensors))
    for j, f0 in enumerate(modes):
        win = np.nonzero(np.abs(freq - f0) <= window_hz)[0]
        peak = win[mean_curve[:, win].argmax(axis=1)]        # (runs,) bin of the peak
        freqs[:, j] = freq[peak]
        for r in range(runs):
            lo, hi = max(peak[r] - 2, 0), peak[r] + 3            # +-2 bins around the peak
            amp = log_frf[r, :, lo:hi].mean(axis=1)
            shapes[r, j] = amp - amp.mean()                    # shape only, not overall level
    return ModalFeatures(freqs.astype(np.float32), shapes.astype(np.float32))
