"""Scores.

Balanced accuracy = the average of the per-class recalls. Plain accuracy
would reward always saying "mass added" in the detect task (27 of 32 runs).

Each score is the mean +- std over the repeated splits. With so few runs,
one run changes the score by several points, so small gaps are not real
differences.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, f1_score


def scores(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (task, model, rep), g in df.groupby(["task", "model", "repeat"], sort=False):
        rows.append({"task": task, "model": model, "repeat": rep,
                     "balanced_acc": balanced_accuracy_score(g.y_true, g.y_pred),
                     "macro_f1": f1_score(g.y_true, g.y_pred, average="macro", zero_division=0)})
    return pd.DataFrame(rows)


def summary(df: pd.DataFrame) -> pd.DataFrame:
    s = scores(df)
    out = []
    for (task, model), g in s.groupby(["task", "model"], sort=False):
        row = {"task": task, "model": model}
        for m in ("balanced_acc", "macro_f1"):
            mean, std = g[m].mean(), g[m].std()
            row[m] = f"{mean:.2f}" if len(g) == 1 or np.isnan(std) else f"{mean:.2f} ± {std:.2f}"
        out.append(row)
    return pd.DataFrame(out)


def per_fold_accuracy(df: pd.DataFrame, task: str) -> pd.DataFrame:
    """Accuracy on each held-out fold (used for the unseen-mass test)."""
    g = df[df.task == task]
    return (g.assign(ok=g.y_true == g.y_pred)
             .groupby(["model", "fold"])["ok"].mean().unstack("fold").round(2))


def to_markdown(t: pd.DataFrame) -> str:
    t = t.reset_index() if t.index.name else t
    cols = [str(c) for c in t.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    lines += ["| " + " | ".join(str(v) for v in row) + " |" for row in t.itertuples(index=False)]
    return "\n".join(lines)
