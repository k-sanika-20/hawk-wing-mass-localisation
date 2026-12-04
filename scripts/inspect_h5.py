"""Print the layout of one Hawk HDF5 run: groups, dataset shapes, dtypes,
attributes. Run this first on the real data to confirm where the frequency
axis lives before trusting the physics loss.

    python scripts/inspect_h5.py data/hawk/BR_AR_01.hdf5
"""
import sys

import h5py
import numpy as np


def show(name, obj):
    if isinstance(obj, h5py.Dataset):
        print(f"  {name:40s} {str(obj.shape):18s} {obj.dtype}")
    attrs = {k: (v if np.ndim(v) == 0 else f"array{np.shape(v)}") for k, v in obj.attrs.items()}
    if attrs:
        print(f"  {name:40s} attrs: {attrs}")


with h5py.File(sys.argv[1], "r") as f:
    print("root attrs:", dict(f.attrs))
    keys = list(f.keys())
    print(f"{len(keys)} top-level keys:", keys[:12], "..." if len(keys) > 12 else "")
    for k in [k for k in keys if not isinstance(f[k], h5py.Group)] + ["FRC"] + keys[:3]:
        if k in f:
            show(k, f[k])
            if isinstance(f[k], h5py.Group):
                f[k].visititems(lambda n, o, k=k: show(f"{k}/{n}", o))
    hits = []
    f.visititems(lambda n, o: hits.append(n) if "freq" in n.lower() else None)
    print("frequency-like datasets:", hits or "none")
