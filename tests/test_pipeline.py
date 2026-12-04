"""Offline tests on synthetic data. Several guard against common training bugs.

    python -m pytest -q
"""
import os
import subprocess
import sys

import numpy as np
import pytest
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

from hawk.data import label_from_filename, load_hawk  # noqa: E402
from hawk.experiments import MODELS, make_task, mass_level, run_task  # noqa: E402
from hawk.features import bin_average, frf_curves, modal_features, reference_modes  # noqa: E402
from hawk.graph import knn_graph  # noqa: E402
from hawk.models import SensorGAT  # noqa: E402
from hawk.train import TrainConfig, fit_gat, split_train_val  # noqa: E402


@pytest.fixture(scope="module")
def synth(tmp_path_factory):
    out = tmp_path_factory.mktemp("synth")
    subprocess.run([sys.executable, os.path.join(ROOT, "scripts", "make_synthetic.py"), str(out),
                    "--bins", "1025", "--healthy", "8", "--per-damage", "6"], check=True, capture_output=True)
    d = load_hawk(str(out))
    curves = frf_curves(d.frf, d.freq, n_bins=64)
    modes = reference_modes(d.frf, d.freq, k=6)
    modal = modal_features(d.frf, d.freq, modes)
    mask, _ = knn_graph(d.coords, k=6)
    return d, curves, modes, modal, mask


# ---- data -------------------------------------------------------------------

def test_labels_from_filenames():
    assert label_from_filename("BR_AR_01.hdf5") == 0
    assert label_from_filename("FLS_AR_02.hdf5") == 0
    assert label_from_filename("DS_CTE_19.hdf5") == 1
    assert label_from_filename("DS_RLE_10.hdf5") == 2
    assert label_from_filename("DS_TLE_01.hdf5") == 3
    assert label_from_filename("SBW_header.hdf5") is None


def test_loader(synth):
    d, *_ = synth
    assert d.frf.shape == (26, 55, 1025)
    assert not any(s.startswith(("TRI", "EXH", "FRC")) or s == "ACC-NOPOS" for s in d.sensors)
    assert d.freq is not None
    assert d.is_burst_random.sum() == 22          # 4 of the 8 healthy runs are sweeps
    assert set(d.added_mass[d.labels > 0]) == {2000.0, 4000.0, 8000.0}


# ---- features ---------------------------------------------------------------

def test_bin_average():
    assert np.allclose(bin_average(np.arange(1, 17, dtype=float), 4), [2.5, 6.5, 10.5, 14.5])


def test_curves_are_per_run(synth):
    """Changing one run must not change any other run's features."""
    d, curves, *_ = synth
    frf = d.frf.copy()
    frf[0] *= 50
    assert np.allclose(frf_curves(frf, d.freq, n_bins=64)[1:], curves[1:], atol=1e-5)


def test_added_mass_lowers_natural_frequencies(synth):
    """The physics the modal features rely on: w = sqrt(k/m)."""
    d, _, modes, modal, _ = synth
    healthy = modal.freqs[d.labels == 0].mean(0)
    heavy = modal.freqs[(d.labels > 0) & (d.added_mass == 8000)].mean(0)
    bin_width = d.freq[1] - d.freq[0]
    assert (heavy <= healthy + bin_width).all()       # no mode rises (up to peak-picking resolution)
    assert (heavy - healthy).mean() < 0               # and on average they fall


def test_mode_shapes_are_level_free(synth):
    _, _, _, modal, _ = synth
    assert np.allclose(modal.shapes.mean(-1), 0, atol=1e-5)


# ---- model ------------------------------------------------------------------

def test_every_layer_exists_before_training(synth):
    """A layer created inside forward() would be missed by the optimizer."""
    _, curves, _, _, mask = synth
    model = SensorGAT(curves.shape[-1], mask, 4)
    before = {n for n, _ in model.named_parameters()}
    model(torch.as_tensor(curves[:2]))
    assert {n for n, _ in model.named_parameters()} == before


def test_attention_is_real_and_stays_on_the_graph(synth):
    """Attention weights must depend on the input and be zero between
    sensors that are not neighbours."""
    _, curves, _, _, mask = synth
    model = SensorGAT(curves.shape[-1], mask, 4).eval()
    a1 = model(torch.as_tensor(curves[:1]))["attention"][0]
    a2 = model(torch.as_tensor(curves[-1:]))["attention"][0]
    assert not torch.allclose(a1, a2)
    assert torch.allclose(a1.sum(-1), torch.ones(len(mask)), atol=1e-5)
    off_graph = ~torch.as_tensor(mask | np.eye(len(mask), dtype=bool))
    assert (a1[off_graph] == 0).all()


def test_best_checkpoint_is_a_copy(synth):
    """state_dict() is a live reference; without a copy, 'best' becomes the
    last epoch. The returned model must reproduce the lowest validation loss."""
    d, curves, _, _, mask = synth
    y = d.labels
    cfg = TrainConfig(epochs=40, patience=100, lr=3e-3, hidden=16)
    model, history = fit_gat(curves, y, mask, 4, cfg)
    tr, va = split_train_val(y, cfg.val_frac, cfg.seed)
    from hawk.train import class_weights
    with torch.no_grad():
        loss = torch.nn.functional.cross_entropy(model(torch.as_tensor(curves[va]))["logits"],
                                                 torch.as_tensor(y[va]).long(),
                                                 weight=class_weights(y[tr], 4)).item()
    assert loss == pytest.approx(min(history), rel=1e-4)
    assert int(np.argmin(history)) < len(history) - 1 or len(history) == cfg.epochs


# ---- tasks ------------------------------------------------------------------

def test_detect_uses_burst_random_only(synth):
    d, *_ = synth
    t = make_task("detect", d.labels, d.is_burst_random, d.added_mass, repeats=2)
    assert d.is_burst_random[t.runs].all()


def test_unseen_mass_folds_hold_out_one_level(synth):
    d, *_ = synth
    t = make_task("locate_new_mass", d.labels, d.is_burst_random, d.added_mass)
    level = mass_level(t.y, d.added_mass[t.runs])
    for _, fold, tr, te in t.splits:
        assert set(level[te]) == {fold} and fold not in set(level[tr])
        assert set(t.y[te]) == {0, 1, 2}             # every location is tested


def test_splits_never_overlap(synth):
    d, *_ = synth
    for name in ("detect", "locate", "all_runs"):
        t = make_task(name, d.labels, d.is_burst_random, d.added_mass, repeats=2)
        for _, _, tr, te in t.splits:
            assert not set(tr) & set(te)


def test_all_models_run(synth):
    d, curves, _, modal, mask = synth
    t = make_task("locate", d.labels, d.is_burst_random, d.added_mass, repeats=1)
    import hawk.train as train
    fast = TrainConfig(epochs=5, hidden=16)
    orig = train.TrainConfig
    try:
        train.TrainConfig = lambda **kw: fast            # keep the GAT quick in tests
        import hawk.experiments as ex
        ex.TrainConfig = train.TrainConfig
        df = run_task(t, MODELS, curves, modal, mask, d.files, jobs=1, log=lambda *_: None)
    finally:
        train.TrainConfig = orig
        ex.TrainConfig = orig
    assert set(df.model) == set(MODELS)
    assert len(df) == len(MODELS) * len(t.runs)


def test_node_modal_features_shape(synth):
    from hawk.experiments import node_modal_features
    _, _, modes, modal, mask = synth
    x = node_modal_features(modal)
    assert x.shape == (len(modal.freqs), len(mask), 2 * len(modes))
    assert np.allclose(x[:, 0, len(modes):], x[:, -1, len(modes):])   # frequencies same on every sensor


def test_scaling_uses_training_runs_only():
    from hawk.experiments import standardise_on_train
    x = np.random.default_rng(0).normal(size=(10, 5, 3)).astype(np.float32)
    tr = np.arange(6)
    changed = x.copy()
    changed[6:] += 100.0                          # change only the test runs
    assert np.allclose(standardise_on_train(x, tr)[:6], standardise_on_train(changed, tr)[:6])
