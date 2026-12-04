"""Load the Hawk starboard-wing (SBW) HDF5 test runs into arrays.

Layout of the real dataset (checked with scripts/inspect_h5.py):
- one file per run; root attributes record the test conditions
  (addedMassg, excitationType, excitationLevelV, date, notes)
- one group per channel, each with X/Y/Z position attributes and
  `spectra`, `frequencyResponseFunction` (g/N) and `coherenceSpectrum`
  datasets of shape (8193, 10): 10 repeated bursts or sweeps
- `FRC` is the force channel; EXH and TRI-* are skipped (no position / not
  on the wing grid)
- the frequency axis (0-256 Hz, 0.03125 Hz steps) lives in SBW_header.hdf5

The "damage" runs (DS_*) are added masses bolted at three locations. They
are pseudo-damage, not cracks.

Design choices: sensors are matched by name across files, the measured FRFs
are used, test conditions are kept so confounds can be checked, and nothing
is normalised across runs here.
"""
from __future__ import annotations

import os
import warnings
from dataclasses import dataclass, field

import h5py
import numpy as np

LABEL_NAMES = ["Healthy", "CTE", "RLE", "TLE"]
SKIP_CHANNELS = {"FRC", "EXH", "TRI-X", "TRI-Y", "TRI-Z"}
FREQ_NAMES = {"freq", "frequency", "frequencies", "f_axis", "freqs"}
HEADER_FILE = "SBW_header.hdf5"
HEADER_FREQ = "LMS/xData/freq"
CACHE_VERSION = 2


def label_from_filename(name: str) -> int | None:
    """Healthy runs carry 'AR' and no 'DS'; damage runs are DS_<location>."""
    if "DS_CTE" in name:
        return 1
    if "DS_RLE" in name:
        return 2
    if "DS_TLE" in name:
        return 3
    if "AR" in name and "DS" not in name:
        return 0
    return None


@dataclass
class HawkData:
    spectra: np.ndarray          # (runs, sensors, bins) |acceleration|, mean over repeats
    frf: np.ndarray              # (runs, sensors, bins) |mean complex FRF| in g/N
    coherence: np.ndarray        # (runs, sensors, bins) mean coherence, 0..1
    force: np.ndarray            # (runs, bins) |force|, mean over repeats
    freq: np.ndarray | None      # (bins,) Hz
    coords: np.ndarray           # (sensors, 3) mm
    labels: np.ndarray           # (runs,) 0..3
    added_mass: np.ndarray       # (runs,) grams
    excitation: np.ndarray       # (runs,) e.g. "Burst Random", "Log Sine Sweep - Up"
    level: np.ndarray            # (runs,) excitation level, V
    date: np.ndarray             # (runs,) "dd/mm/yyyy"
    files: list[str] = field(default_factory=list)
    sensors: list[str] = field(default_factory=list)

    @property
    def groups(self) -> np.ndarray:
        """Test configuration of each run, e.g. BR_AR, FLS_AR, DS_CTE."""
        return np.asarray([os.path.splitext(f)[0].rsplit("_", 1)[0] for f in self.files])

    @property
    def binary_labels(self) -> np.ndarray:
        return (self.labels != 0).astype(int)

    @property
    def is_burst_random(self) -> np.ndarray:
        return np.char.find(self.excitation.astype(str), "Burst") >= 0

    def subset(self, idx) -> "HawkData":
        idx = np.asarray(idx)
        if idx.dtype == bool:
            idx = np.nonzero(idx)[0]
        per_run = ("spectra", "frf", "coherence", "force", "labels", "added_mass", "excitation", "level", "date")
        kw = {k: getattr(self, k)[idx] for k in per_run}
        return HawkData(freq=self.freq, coords=self.coords, files=[self.files[i] for i in idx],
                        sensors=self.sensors, **kw)

    def summary(self) -> str:
        counts = np.bincount(self.labels, minlength=4)
        cls = ", ".join(f"{n}={c}" for n, c in zip(LABEL_NAMES, counts))
        axis = "Hz axis" if self.freq is not None else "NO frequency axis"
        return (f"{len(self.files)} runs x {len(self.sensors)} sensors x {self.frf.shape[-1]} bins"
                f" | {cls} | {axis}")


def _mean_abs(ds: h5py.Dataset) -> np.ndarray:
    a = np.abs(ds[()])
    return a.mean(axis=1) if a.ndim == 2 else a


def _abs_mean(ds: h5py.Dataset) -> np.ndarray:
    """Average the complex FRF over repeats first, then take the magnitude."""
    a = ds[()]
    return np.abs(a.mean(axis=1) if a.ndim == 2 else a)


def _attr(f, key, default):
    v = f.attrs.get(key, default)
    return v.decode() if isinstance(v, bytes) else v


def _find_freq(f: h5py.File, n_bins: int) -> np.ndarray | None:
    found: list[np.ndarray] = []

    def visit(name, obj):
        if isinstance(obj, h5py.Dataset) and name.split("/")[-1].lower() in FREQ_NAMES:
            arr = np.asarray(obj[()]).ravel()
            if arr.size == n_bins:
                found.append(arr.astype(float))

    f.visititems(visit)
    return found[0] if found else None


def load_hawk(data_dir: str, cache: str | None = None) -> HawkData:
    """Read every labelled run. With `cache`, arrays go to an .npz after the
    first read (the raw files are ~185 MB each)."""
    if cache and os.path.exists(cache):
        z = np.load(cache, allow_pickle=False)
        if int(z.get("version", 0)) == CACHE_VERSION:
            kw = {k: z[k] for k in z.files if k not in ("version", "files", "sensors", "freq")}
            return HawkData(freq=z["freq"] if z["freq"].size else None,
                            files=list(z["files"]), sensors=list(z["sensors"]), **kw)
    data = _read_runs(data_dir)
    if cache:
        os.makedirs(os.path.dirname(os.path.abspath(cache)), exist_ok=True)
        arrays = {k: getattr(data, k) for k in ("spectra", "frf", "coherence", "force", "coords", "labels",
                                                "added_mass", "excitation", "level", "date")}
        np.savez(cache, version=CACHE_VERSION, files=np.array(data.files), sensors=np.array(data.sensors),
                 freq=data.freq if data.freq is not None else np.array([]), **arrays)
    return data


def _read_runs(data_dir: str) -> HawkData:
    files = sorted(fn for fn in os.listdir(data_dir)
                   if fn.lower().endswith((".hdf5", ".h5")) and label_from_filename(fn) is not None)
    if not files:
        raise FileNotFoundError(f"no labelled .hdf5 runs in {data_dir}")

    runs, forces, coord_maps, meta = [], [], [], []
    freq = None
    for fn in files:
        with h5py.File(os.path.join(data_dir, fn), "r") as f:
            force = _mean_abs(f["FRC"]["spectra"])
            chans, coords = {}, {}
            for key in f.keys():
                g = f[key]
                if key in SKIP_CHANNELS or not isinstance(g, h5py.Group) or "spectra" not in g:
                    continue
                try:
                    xyz = np.asarray([g.attrs.get(a, np.nan) for a in ("X", "Y", "Z")], dtype=float)
                except (TypeError, ValueError):
                    continue          # empty-string positions
                if np.isnan(xyz).any():
                    continue          # sensors without a position cannot sit on the graph
                spec = _mean_abs(g["spectra"])
                frf = _abs_mean(g["frequencyResponseFunction"]) if "frequencyResponseFunction" in g \
                    else spec / (force + 1e-12)
                coh = _mean_abs(g["coherenceSpectrum"]) if "coherenceSpectrum" in g else np.ones_like(spec)
                chans[key] = (spec, frf, coh)
                coords[key] = xyz
            if freq is None:
                freq = _find_freq(f, force.shape[0])
            meta.append((float(_attr(f, "addedMassg", 0.0)), str(_attr(f, "excitationType", "")),
                         float(_attr(f, "excitationLevelV", np.nan)), str(_attr(f, "date", "")).split(" ")[0]))
        runs.append(chans)
        forces.append(force)
        coord_maps.append(coords)

    header = os.path.join(data_dir, HEADER_FILE)
    if freq is None and os.path.exists(header):
        with h5py.File(header, "r") as f:
            if HEADER_FREQ in f and f[HEADER_FREQ].shape[0] == forces[0].shape[0]:
                freq = f[HEADER_FREQ][()].astype(float)
    if freq is None:
        warnings.warn("no frequency axis found; physics loss will use bin index")

    common = sorted(set.intersection(*(set(r) for r in runs)))
    dropped = set.union(*(set(r) for r in runs)) - set(common)
    if dropped:
        warnings.warn(f"{len(dropped)} sensors missing from some runs were dropped: {sorted(dropped)[:8]}")

    def stack(i):
        return np.stack([np.stack([r[s][i] for s in common]) for r in runs]).astype(np.float32)

    m = list(zip(*meta))
    return HawkData(spectra=stack(0), frf=stack(1), coherence=stack(2),
                    force=np.stack(forces).astype(np.float32), freq=freq,
                    coords=np.stack([coord_maps[0][s] for s in common]),
                    labels=np.asarray([label_from_filename(fn) for fn in files]),
                    added_mass=np.asarray(m[0]), excitation=np.asarray(m[1]), level=np.asarray(m[2]),
                    date=np.asarray(m[3]), files=files, sensors=common)
