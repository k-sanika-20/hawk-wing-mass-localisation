"""Write synthetic Hawk-like HDF5 runs, for tests and dry runs.

A spring-mass model of a cantilever wing (sensor grid, clamped at the root).
Like the real dataset, "damage" is extra mass added in one region (three
mass levels per region), healthy runs mix burst-random and sine-sweep
excitation, and every sensor has spectra, an FRF and a coherence spectrum.

    python scripts/make_synthetic.py data/synthetic --bins 1025
"""
from __future__ import annotations

import argparse
import os

import h5py
import numpy as np

REGIONS = {  # (span fraction range, chord fraction range)
    "CTE": ((0.35, 0.65), (0.7, 1.0)),
    "RLE": ((0.0, 0.3), (0.0, 0.3)),
    "TLE": ((0.7, 1.0), (0.0, 0.3)),
}


def wing_grid(n_span=11, n_chord=5):
    s, c = np.meshgrid(np.linspace(0, 1, n_span), np.linspace(0, 1, n_chord), indexing="ij")
    return np.stack([s.ravel() * 4.0, c.ravel() * (1.5 - 0.6 * s.ravel()), np.zeros(s.size)], 1)


def region_nodes(coords, region):
    span = coords[:, 0] / coords[:, 0].max()
    chord = coords[:, 1] / (1.5 - 0.6 * span)
    (s0, s1), (c0, c1) = REGIONS[region]
    return (span >= s0) & (span <= s1) & (chord >= c0) & (chord <= c1)


def stiffness(coords, region, rng):
    n = len(coords)
    d = np.linalg.norm(coords[:, None] - coords[None], axis=-1)
    nbrs = np.argsort(d, 1)[:, 1:5]
    k = np.zeros((n, n))
    span = coords[:, 0] / coords[:, 0].max()
    chord = coords[:, 1] / (1.5 - 0.6 * span)
    for i in range(n):
        for j in nbrs[i]:
            kij = 1.0 * (1 + 0.01 * rng.standard_normal())
            k[i, j] = k[j, i] = kij
    big_k = np.diag(k.sum(1)) - k
    big_k[np.diag_indices(n)] += np.where(span < 0.05, 5.0, 1e-3)   # clamped root
    return big_k


def run_spectra(coords, region, extra_mass, freq, rng):
    n = len(coords)
    m = 1.0 + 0.01 * rng.standard_normal(n)
    if region is not None:
        nodes = region_nodes(coords, region)
        m[nodes] += extra_mass / nodes.sum()
    k = stiffness(coords, region, rng)
    ms = 1 / np.sqrt(m)
    lam, phi = np.linalg.eigh(ms[:, None] * k * ms[None])
    phi = ms[:, None] * phi
    wr = np.sqrt(np.clip(lam, 1e-9, None))
    wr = wr / wr[0] * 2 * np.pi * 12.0            # first mode near 12 Hz
    w = 2 * np.pi * freq
    zeta, drive = 0.02, n - 3
    force = (1.0 + 0.1 * rng.standard_normal(len(freq))) * (0.5 + rng.random())
    denom = wr[None] ** 2 - w[:, None] ** 2 + 2j * zeta * wr[None] * w[:, None]   # (F, R)
    accel = (-(w ** 2))[:, None] * ((phi * phi[drive])[None] / denom[:, None, :]).sum(-1)   # (F, N)
    accel = accel * force[:, None]
    noise = 1e-3 * np.abs(accel).mean() * (rng.standard_normal(accel.shape) + 1j * rng.standard_normal(accel.shape))
    return accel + noise, force, accel / force[:, None]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--bins", type=int, default=1025)
    ap.add_argument("--healthy", type=int, default=21)
    ap.add_argument("--per-damage", type=int, default=9)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    rng = np.random.default_rng(a.seed)
    os.makedirs(a.out, exist_ok=True)
    coords = wing_grid()
    freq = np.linspace(0, 400, a.bins)
    plan = [("BR_AR", None, a.healthy)] + [(f"DS_{r}", r, a.per_damage) for r in REGIONS]
    for prefix, region, count in plan:
        for i in range(1, count + 1):
            level = (i - 1) % 3
            extra = [2.0, 4.0, 8.0][level] if region else 0.0
            accel, force, frf = run_spectra(coords, region, extra, freq, rng)
            with h5py.File(os.path.join(a.out, f"{prefix}_{i:02d}.hdf5"), "w") as f:
                f["frequency"] = freq
                sweep = region is None and i % 2 == 0          # half the healthy runs are sweeps
                f.attrs.update(addedMassg=extra * 1000, excitationLevelV=[0.4, 1.2, 2.0][level],
                               excitationType="Linear Sine Sweep - Up" if sweep else "Burst Random",
                               date="01/01/2022 10:00:00", notes="synthetic")
                g = f.create_group("FRC")
                g["spectra"] = np.stack([force, force * 1.01], 1).astype(np.complex64)
                for name in ("TRI-X", "EXH"):
                    f.create_group(name)["spectra"] = np.zeros((a.bins, 2), np.complex64)
                for s, xyz in enumerate(coords):
                    g = f.create_group(f"ACC-{s:02d}")
                    g["spectra"] = np.stack([accel[:, s], accel[:, s] * 1.01], 1).astype(np.complex64)
                    g["frequencyResponseFunction"] = np.stack([frf[:, s], frf[:, s]], 1).astype(np.complex64)
                    g["coherenceSpectrum"] = np.full((a.bins, 2), 0.9, np.complex64)
                    g.attrs.update(X=xyz[0], Y=xyz[1], Z=xyz[2])
                g = f.create_group("ACC-NOPOS")            # no coordinates: must be dropped
                g["spectra"] = np.zeros((a.bins, 2), np.complex64)
    print(f"wrote {sum(c for *_, c in plan)} runs to {a.out}")


if __name__ == "__main__":
    main()
