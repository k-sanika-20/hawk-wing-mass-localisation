# Locating Added Mass on an Aircraft Wing from Vibration Data

Detect whether mass was added to a full-scale BAE Hawk wing, and locate where,
using 55 accelerometers. Physics-based modal features and a graph attention
network over the sensor layout are compared against a simple baseline, with an
evaluation designed to remove a shortcut hidden in the dataset.

**Stack:** Python · PyTorch · scikit-learn · SciPy · h5py

> **Result:** mode-shape features locate the added mass with 0.96 balanced accuracy, including on mass levels never seen in training.

---

## The problem

Structural health monitoring asks: has the structure changed, and where?
Here the change is **added mass** (256 g to 8.4 kg) bolted at one of three
places on the wing:

| location | meaning | masses |
|---|---|---|
| CTE | trailing edge | 256, 620, 898 g |
| RLE | root, leading edge | 898, 4400, 8360 g |
| TLE | tip, leading edge | 256, 620, 898 g |

**Physics:** natural frequency `ω = √(k/m)`. Added mass lowers the natural
frequencies, most for modes where the wing moves a lot at the mass. So
frequencies indicate *how much*, and mode shapes indicate *where*.

## Data

Hawk starboard-wing (SBW) dataset: 48 runs, each the average of 10 repeated
excitations. For every sensor: the measured frequency response function (FRF,
g/N), 0–256 Hz at 0.03125 Hz resolution. 21 healthy runs, 27 with added mass.

### A shortcut in the data

All 27 added-mass runs used **burst-random** excitation, but 16 of the 21
healthy runs used **sine sweeps**. `scripts/confound_check.py` shows the cost:

- the features identify the excitation type with 100 % accuracy
- a model trained without the healthy burst-random runs calls all 5 of them "mass added"

So "healthy vs damaged" over all runs can be solved without seeing any mass.
The detection task here uses **burst-random runs only**.

## Method

**Features** (computed per run; nothing shared across runs)
- *FRF curves:* log FRF, 3–99 Hz, 256 bins, z-scored per sensor
- *Modal features:* 8 natural frequencies (peaks near 4.1, 6.8, 17.0, 22.6,
  27.2, 40.8, 49.3, 64.8 Hz) and the response of every sensor at each peak
  (mode shapes)

**Models**

| model | input |
|---|---|
| PCA + logistic regression (baseline) | FRF curves |
| frequency model: logistic regression | 8 natural frequencies |
| modal model: logistic regression | frequencies + mode shapes |
| graph attention network (GATv2, 2 layers, 4 heads, 14.8k parameters) | FRF curves on a 6-nearest-neighbour sensor graph |
| GAT on modal features (same network, 7.1k parameters) | 16 physics features per sensor (8 frequencies + 8 mode-shape values) on the same graph |

**Tasks**

| task | runs | question |
|---|---|---|
| detect | 32 burst-random | is mass added? |
| locate | 27 with mass | where: CTE, RLE or TLE? |
| locate a new mass | 27 with mass | trained on two mass levels, tested on the unseen third |
| all runs | 48 | 4 classes; reference only (contains the shortcut) |

**Evaluation:** repeated stratified cross-validation (10 repeats), balanced
accuracy and macro-F1 as mean ± std. All settings are fixed in advance; no
tuning on test data.

## Results

Balanced accuracy, mean ± std over 10 repeats (`results/summary.md`):

| task | PCA baseline | frequency model | modal model | GAT | GAT on modal features |
|---|---|---|---|---|---|
| detect (burst-random only) | 1.00 ± 0.01 | **1.00 ± 0.01** | 0.90 ± 0.00 | 0.99 ± 0.03 | 1.00 ± 0.01 |
| locate (CTE / RLE / TLE) | 0.73 ± 0.07 | 0.88 ± 0.04 | **0.96 ± 0.03** | 0.88 ± 0.08 | 0.87 ± 0.05 |
| locate an unseen mass level | 0.70 | 0.78 | **0.96** | 0.93 | 0.78 |
| all runs, 4 classes (reference only) | 0.77 ± 0.04 | 0.89 ± 0.03 | 0.87 ± 0.03 | **0.96 ± 0.03** | 0.90 ± 0.04 |

- **Frequencies detect, shapes locate.** Natural frequencies alone detect added mass. Mode shapes raise localisation from 0.88 to 0.96.
- **It generalises to unseen masses:** 0.96 when the test mass level was never seen in training.
- **The GAT is competitive** (0.93 on unseen masses, best on all runs), but with 18 training runs per split, a linear model on physics features is the strongest and most interpretable choice.
- Added mass lowers the natural frequencies, as expected: e.g. the 7.07 Hz mode falls to 6.79 Hz with mass at CTE (`results/modes.md`).

**When does a graph network help?**

1. **Match the model to the data.** With 27 runs and a fixed set of 55 sensors, physics features plus a linear model win.
2. **Graph structure helps when learning from raw signals.** On FRF curves, the GAT reaches 0.93 on an unseen mass; PCA on the same curves reaches 0.70.
3. **Pooling discards location.** The GAT averages all sensors into one vector, so it cannot use *which* sensor changed. Given the same modal features as the modal model, it drops from 0.96 to 0.87 (locate) and 0.78 (unseen mass). Localisation needs node-level outputs, or no pooling.
4. **Where a GAT pays off:** large or changing sensor networks, transfer between structures, robustness to failed sensors, and node-level tasks (traffic, power grids, molecules, fraud).

## Running it

```bash
pip install -r requirements.txt
python -m pytest -q                                    # 15 offline tests, synthetic data

# put the Hawk .hdf5 files (and SBW_header.hdf5) in data/hawk/
python scripts/inspect_h5.py data/hawk/BR_AR_01.hdf5   # file layout
python scripts/confound_check.py --data-dir data/hawk  # the excitation shortcut
python scripts/run_experiments.py --data-dir data/hawk # all models, all tasks
```

CPU only. The first load reads ~8.8 GB and caches the arrays; later runs start in seconds.

## Documentation

- [docs/EXPLAIN.md](docs/EXPLAIN.md): the whole project in plain language
- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md): pipeline, shapes, layers, parameters, training settings

## Layout

```
src/hawk/
  data.py         HDF5 runs -> arrays (FRF, coherence, test conditions), cached
  features.py     FRF curves, reference modes, natural frequencies, mode shapes
  graph.py        6-nearest-neighbour sensor graph
  models.py       graph attention network
  train.py        GAT training with early stopping
  experiments.py  tasks, splits, models
  stats.py        balanced accuracy, macro-F1, mean ± std
scripts/          run_experiments, confound_check, inspect_h5, make_synthetic
tests/            offline tests
docs/             EXPLAIN.md, ARCHITECTURE.md
```

## Limitations

- **Small data:** 27 runs with mass, 5 healthy burst-random runs. One run moves a score by several points.
- **Added mass is pseudo-damage.** It shifts frequencies like real damage but is not a crack or stiffness loss.
- **Healthy burst-random runs were recorded on one day** (January), the mass runs in March–May. Temperature also shifts natural frequencies, so detection may partly reflect the date.
- RLE carries much heavier masses than CTE and TLE, which makes RLE easier to recognise.
