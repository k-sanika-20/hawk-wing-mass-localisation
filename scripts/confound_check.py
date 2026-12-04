"""Is the healthy-vs-damaged result learning damage, or the excitation type?

In this dataset every damage run used burst-random excitation, but 16 of
the 21 healthy runs were sine sweeps. A classifier can separate the classes
by recognising sweep vs burst without seeing any damage. This script measures
that with a deliberately simple model (PCA + logistic regression), so the
result does not depend on any deep model.

    python scripts/confound_check.py --data-dir data/hawk
Writes results/confound_check.md
"""
from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import numpy as np  # noqa: E402
from sklearn.decomposition import PCA  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import balanced_accuracy_score  # noqa: E402
from sklearn.model_selection import LeaveOneOut  # noqa: E402
from sklearn.pipeline import make_pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

from hawk.data import load_hawk  # noqa: E402
from hawk.features import bin_average  # noqa: E402


def spectra_features(d):
    """Raw response spectra: |spectra| averaged over repeats, z-scored per run and sensor."""
    x = bin_average(d.spectra[..., 1:], 512)
    x = (x - x.mean(-1, keepdims=True)) / (x.std(-1, keepdims=True) + 1e-8)
    return x.reshape(len(x), -1)


def frf_features(d):
    """Measured FRF magnitude: log, binned, z-scored per run and sensor."""
    x = bin_average(np.log10(d.frf[..., 1:] + 1e-12), 512)
    x = (x - x.mean(-1, keepdims=True)) / (x.std(-1, keepdims=True) + 1e-8)
    return x.reshape(len(x), -1)


def model():
    return make_pipeline(StandardScaler(), PCA(n_components=5), LogisticRegression(max_iter=5000, class_weight="balanced"))


def loocv(x, y):
    pred = np.empty_like(y)
    for tr, te in LeaveOneOut().split(x):
        if len(np.unique(y[tr])) < 2:
            pred[te] = y[tr][0]
            continue
        pred[te] = model().fit(x[tr], y[tr]).predict(x[te])
    return pred


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data/hawk")
    ap.add_argument("--out", default="results/confound_check.md")
    a = ap.parse_args()

    d = load_hawk(a.data_dir, cache=os.path.join(a.data_dir, "_cache.npz"))
    burst = d.is_burst_random
    healthy = d.labels == 0
    yb = d.binary_labels
    lines = ["# Confound check: excitation type vs damage", "",
             f"Runs: {len(yb)}. Burst random: {int(burst.sum())} "
             f"(healthy {int((burst & healthy).sum())}, damaged {int((burst & ~healthy).sum())}). "
             f"Sine sweep: {int((~burst).sum())} (all healthy).", "",
             "Model: standardise, PCA(5), logistic regression. Scores are balanced accuracy.", "",
             "| test | raw response spectra | measured FRF |", "|---|---|---|"]

    rows = []
    for name, feat in (("spectra", spectra_features(d)), ("frf", frf_features(d))):
        r = {}
        # 1. can the features tell sweep from burst among HEALTHY runs only?
        h = np.nonzero(healthy)[0]
        r["exc"] = balanced_accuracy_score(burst[h].astype(int), loocv(feat[h], burst[h].astype(int)))
        # 2. healthy vs damaged, all 48 runs
        p = loocv(feat, yb)
        r["all"] = balanced_accuracy_score(yb, p)
        r["br_ok"] = int((p[healthy & burst] == 0).sum())
        r["sweep_ok"] = int((p[healthy & ~burst] == 0).sum())
        # 3. same task, burst-random runs only (no excitation difference)
        b = np.nonzero(burst)[0]
        r["burst"] = balanced_accuracy_score(yb[b], loocv(feat[b], yb[b]))
        # 4. train with sweep-healthy vs damaged, test on the 5 burst-random healthy runs
        tr = np.nonzero(~(healthy & burst))[0]
        te = np.nonzero(healthy & burst)[0]
        r["transfer"] = int((model().fit(feat[tr], yb[tr]).predict(feat[te]) == 0).sum())
        rows.append(r)

    v, f = rows
    n_br, n_sw = int((healthy & burst).sum()), int((healthy & ~burst).sum())
    lines += [
        f"| 1. sweep vs burst, healthy runs only | {v['exc']:.2f} | {f['exc']:.2f} |",
        f"| 2. healthy vs damaged, all 48 runs | {v['all']:.2f} | {f['all']:.2f} |",
        f"|    healthy burst-random runs called healthy | {v['br_ok']}/{n_br} | {f['br_ok']}/{n_br} |",
        f"|    healthy sweep runs called healthy | {v['sweep_ok']}/{n_sw} | {f['sweep_ok']}/{n_sw} |",
        f"| 3. healthy vs damaged, burst-random runs only | {v['burst']:.2f} | {f['burst']:.2f} |",
        f"| 4. train on sweep-healthy vs damaged; burst-random healthy runs called healthy | "
        f"{v['transfer']}/{n_br} | {f['transfer']}/{n_br} |", "",
        "Reading: if test 1 is near 1.0, the features encode the excitation type. If test 4 "
        "calls the burst-random healthy runs damaged, the classifier learned 'burst random = "
        "damaged', not damage itself.",
    ]
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
