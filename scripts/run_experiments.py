"""Run every model on every task and write the results.

    python scripts/run_experiments.py --data-dir data/hawk

Writes results/predictions.csv, results/summary.md and results/modes.md.
"""
from __future__ import annotations

import argparse
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from hawk.data import load_hawk  # noqa: E402
from hawk.experiments import MODELS, TASKS, make_task, mass_level, run_task  # noqa: E402
from hawk.features import frf_curves, modal_features, reference_modes  # noqa: E402
from hawk.graph import knn_graph  # noqa: E402
from hawk.stats import per_fold_accuracy, summary, to_markdown  # noqa: E402


def mode_table(d, modal, modes) -> str:
    """Average natural frequency per class: the added-mass effect in plain numbers."""
    burst = d.is_burst_random
    names = ["Healthy (burst)", "CTE", "RLE", "TLE"]
    lines = ["| mode | " + " | ".join(names) + " |", "|" + "---|" * (len(names) + 1)]
    for j, f0 in enumerate(modes):
        cells = [f"{modal.freqs[burst & (d.labels == c), j].mean():.2f}" for c in range(4)]
        lines.append(f"| {f0:.2f} Hz | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data/hawk")
    ap.add_argument("--tasks", nargs="+", default=list(TASKS), choices=TASKS)
    ap.add_argument("--models", nargs="+", default=list(MODELS), choices=MODELS)
    ap.add_argument("--repeats", type=int, default=10)
    ap.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    ap.add_argument("--out", default="results")
    ap.add_argument("--summarize-only", action="store_true",
                    help="rebuild summary.md and modes.md from predictions.csv without training")
    ap.add_argument("--merge", action="store_true",
                    help="keep earlier predictions of the models not run now")
    a = ap.parse_args()

    t0 = time.time()
    d = load_hawk(a.data_dir, cache=os.path.join(a.data_dir, "_cache.npz"))
    print(d.summary())
    curves = frf_curves(d.frf, d.freq)
    modes = reference_modes(d.frf, d.freq)
    modal = modal_features(d.frf, d.freq, modes)
    mask, _ = knn_graph(d.coords, k=6)
    print(f"modes (Hz): {np.round(modes, 2).tolist()} | graph edges: {mask.sum() // 2}")

    frames = []
    if a.summarize_only:
        a.merge, a.models = True, []
    for name in (a.tasks if not a.summarize_only else []):
        task = make_task(name, d.labels, d.is_burst_random, d.added_mass, repeats=a.repeats)
        print(f"\n{name}: {len(task.runs)} runs, classes {np.bincount(task.y).tolist()}, {len(task.splits)} splits")
        frames.append(run_task(task, a.models, curves, modal, mask, d.files, jobs=a.jobs))
    df = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=["task", "model"])
    pred_path = os.path.join(a.out, "predictions.csv")
    if a.merge and os.path.exists(pred_path):
        old = pd.read_csv(pred_path)
        old = old[~old.model.isin(a.models)]
        df = pd.concat([old, df], ignore_index=True)
    order = {m: i for i, m in enumerate(MODELS)}
    df = df.sort_values(["task", "model", "repeat", "fold", "run"],
                        key=lambda s: s.map(order) if s.name == "model"
                        else s.map({t: i for i, t in enumerate(TASKS)}) if s.name == "task"
                        else s).reset_index(drop=True)
    a.tasks = [t for t in TASKS if t in set(df.task)]

    os.makedirs(a.out, exist_ok=True)
    df.to_csv(os.path.join(a.out, "predictions.csv"), index=False)
    table = summary(df)
    print("\n" + table.to_string(index=False))

    with open(os.path.join(a.out, "summary.md"), "w", encoding="utf-8") as f:
        f.write("# Results\n\n" + d.summary() + "\n\n")
        f.write(f"Repeated stratified splits: {a.repeats} repeats (detect 5-fold, locate 3-fold, "
                "all_runs 6-fold). locate_new_mass: 3 folds, one per mass level.\n")
        f.write("Scores: mean ± std over repeats.\n\n")
        f.write(to_markdown(table) + "\n")
        if "locate_new_mass" in a.tasks:
            f.write("\n## Unseen mass level: accuracy per held-out level\n\n")
            f.write("Fold 0 = lightest mass at each location, 2 = heaviest.\n\n")
            f.write(to_markdown(per_fold_accuracy(df, "locate_new_mass")) + "\n")
    with open(os.path.join(a.out, "modes.md"), "w", encoding="utf-8") as f:
        f.write("# Natural frequencies per class (burst-random runs, mean)\n\n")
        f.write("Added mass lowers natural frequencies (w = sqrt(k/m)).\n\n")
        f.write(mode_table(d, modal, modes) + "\n")
    print(f"\ndone in {(time.time() - t0) / 60:.1f} min -> {a.out}/")


if __name__ == "__main__":
    main()
