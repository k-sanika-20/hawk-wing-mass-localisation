# Pipeline and architecture — technical reference

Every number here comes from the code and the real data. Shapes are written as
(runs, sensors, frequency points). For the simple-English story see
[EXPLAIN.md](EXPLAIN.md).

```
 48 HDF5 files (one per run, ~185 MB each) + SBW_header.hdf5 (frequency axis)
        │  data.py: read FRF of 55 sensors, average 10 repeats, read test conditions
        ▼
 FRF magnitude (48, 55, 8193), 0–256 Hz, Δf = 0.03125 Hz       ──► cache: data/hawk/_cache.npz
        │
        ├── features.frf_curves ─► log10 → 3–99 Hz → 256 bins → z-score per run & sensor
        │        (48, 55, 256)  ──────────► PCA + logistic regression
        │                       ──────────► GAT  (+ kNN sensor graph from X/Y/Z positions)
        │
        └── features.modal_features ─► 8 natural frequencies + 8×55 mode shapes
                 (48, 8) / (48, 448) ──────► logistic regression (frequency model / modal model)
                 (48, 55, 16) per sensor ──► GAT on modal features (same graph)
        ▼
 experiments.py: task → run subset + train/test splits → fit → predict
        ▼
 stats.py: balanced accuracy, macro-F1, mean ± std over repeats → results/summary.md
```

---

## 1. Raw data

**Source:** Hawk starboard-wing (SBW) dataset, full-scale vibration tests on a BAE Hawk T1A wing (Laboratory for Verification and Validation, University of Sheffield). Downloaded as one zip (8.8 GB), 49 files.

**One file = one run.** Inside each file:

| item | content |
|---|---|
| root attributes | `addedMassg`, `excitationType`, `excitationLevelV`, `date`, `notes`, `repetitions` = 10, `spectralLines` = 8192, `recordingBandwith` = 256 |
| one group per channel (e.g. `LLC-01`) | attributes `X`, `Y`, `Z` (sensor position, mm) |
| `<channel>/spectra` | (8193, 10) complex: response spectrum of each of the 10 repeats, in g |
| `<channel>/frequencyResponseFunction` | (8193, 10) complex: FRF, acceleration / force, in g/N |
| `<channel>/coherenceSpectrum` | (8193, 10): coherence, 0–1 (how linear and noise-free the measurement is) |
| `FRC/spectra` | force at the shaker (load cell), in N |
| `EXH`, `TRI-X/Y/Z` | exciter head and triaxial channels: skipped (no usable position) |

`SBW_header.hdf5` holds the frequency axis: `LMS/xData/freq`, 8193 points, 0 to 256 Hz, step 0.03125 Hz.

**Runs (48)**

| group | runs | added mass | excitation |
|---|---|---|---|
| BR_AR (healthy) | 5 | 0 | burst random |
| FLS / FSS / RLS / RSS _AR (healthy) | 16 | 0 | sine sweeps (log/linear, up/down) |
| DS_CTE | 9 | 256, 620, 898 g | burst random |
| DS_RLE | 9 | 898, 4400, 8360 g | burst random |
| DS_TLE | 9 | 256, 620, 898 g | burst random |

Each mass is tested at 3 excitation levels (0.4, 1.2, 2.0 V), so 3 masses × 3 levels = 9 runs per location.

---

## 2. Loading — `src/hawk/data.py`

1. List the `.hdf5` files and label each one from its name: `DS_CTE` → 1, `DS_RLE` → 2, `DS_TLE` → 3, `*_AR` without `DS` → 0 (healthy). The header file gets no label and is skipped.
2. For every channel that has a numeric X/Y/Z position (and is not FRC/EXH/TRI):
   - **FRF:** average the 10 complex repeats first, then take the magnitude: `|mean(H)|`. Averaging complex values keeps the phase consistent, so random noise cancels.
   - **spectra** (raw response) and **coherence:** mean of magnitudes over the 10 repeats.
3. Keep only the sensors present in **every** run, matched **by name** (not by position in the file, which could silently misalign them), sorted → **55 sensors**.
4. Read the test conditions from the root attributes (added mass, excitation type and level, date).
5. Read the frequency axis from the header.
6. Save everything to `data/hawk/_cache.npz`. The first read takes about 3 minutes; later reads take seconds.

**Output:** `HawkData` with `frf` (48, 55, 8193) float32, `coords` (55, 3) mm, `labels`, `added_mass`, `excitation`, `level`, `date`, `files`, `sensors`.

Sensor names come from the dataset (9 groups: LLC 7, LLG 6, LRT 4, LTC 7, ULC 7, ULE 7, URT 3, UTC 7, UTE 7). Positions span about 0–4074 mm along the span and 50–2115 mm along the chord.

---

## 3. Preprocessing — `src/hawk/features.py`

Everything is computed **per run**. No statistic is shared across runs, so no test run can leak into training through preprocessing.

### 3a. FRF curves (input to PCA baseline and `gat`)

| step | operation | shape |
|---|---|---|
| 1 | `log10(|FRF| + 1e-12)`: peaks span orders of magnitude | (48, 55, 8193) |
| 2 | keep 3–100 Hz: wing modes are here; coherence is ~0.1 below 5 Hz | (48, 55, 3105) |
| 3 | average blocks of 12 points → 256 bins of 0.375 Hz (the last 33 points are dropped, so the band ends at 98.97 Hz) | (48, 55, 256) |
| 4 | z-score each sensor's curve inside each run (mean 0, std 1) | (48, 55, 256) |

### 3b. Modal features (the physics features)

1. **Reference modes.** Average the log-FRF over all runs and sensors (3–100 Hz) and find peaks with `scipy.signal.find_peaks` (prominence 0.1, at least 16 points = 0.5 Hz apart). Keep the 8 most prominent:
   **4.13, 6.81, 17.03, 22.59, 27.16, 40.81, 49.34, 64.75 Hz.**
   This uses no labels.
2. **Natural frequencies per run.** For each reference mode, look within ±1.5 Hz on that run's sensor-averaged log-FRF and take the highest point → (48, 8), at full 0.03125 Hz resolution.
3. **Mode shapes per run.** At each run's peak, average each sensor's log-FRF over ±2 points (5 points), then subtract the mean over sensors. That removes the overall level and keeps the *shape* → (48, 8, 55).
4. **Feature tables:** frequency model = 8 numbers per run; modal model = 8 + 8 × 55 = **448** numbers per run.

---

## 4. Sensor graph — `src/hawk/graph.py`

- Standardise the X, Y, Z coordinates (so millimetres along span and chord count equally).
- Connect each sensor to its **6 nearest neighbours** (Euclidean distance), then make it symmetric (if i→j then j→i).
- Result: **197 undirected edges**, degree 6–12 (median 7). Self-loops are added inside the attention layer.

---

## 5. Models

### 5a. Logistic-regression models (scikit-learn)

All are pipelines, so scaling and PCA are **fitted on the training runs only** inside each split.

| model | pipeline | input size |
|---|---|---|
| `pca_logreg` | StandardScaler → PCA(5) → LogisticRegression(C = 1.0) | 55 × 256 = 14,080 |
| `freq_logreg` | StandardScaler → LogisticRegression(C = 1.0) | 8 |
| `modal_logreg` | StandardScaler → LogisticRegression(C = 0.1, stronger regularisation for 448 features) | 448 |

Common settings: L2 penalty, lbfgs solver, `max_iter` = 5000, `class_weight = "balanced"` (each class counts equally despite different sizes). Multi-class uses multinomial (softmax) logistic regression.

### 5b. Graph attention network — `src/hawk/models.py`

```
input            (B, 55, 256)          B = runs in the batch
encoder          Linear(256 → 32) → ELU → Dropout(0.3)            (B, 55, 32)
GAT layer 1      4 heads × 8 dims, residual + LayerNorm           (B, 55, 32)
GAT layer 2      4 heads × 8 dims, residual + LayerNorm           (B, 55, 32)
pooling          [mean over sensors, max over sensors]            (B, 64)
classifier       Dropout(0.3) → Linear(64 → n_classes)            (B, n_classes)
```

**Inside one GAT layer** (GATv2 scoring, dense, masked to the graph):

```
src = W_src h,  dst = W_dst h,  val = W_val h           each Linear(32 → 32, no bias), split into 4 heads of 8
score[i, j] = a · LeakyReLU_0.2( dst_i + src_j )        a: learnable vector per head (4 × 8)
score[i, j] = -inf  if j is not a neighbour of i (or i itself)
weight[i, :] = softmax_j( score[i, :] )                  the attention weights; each row sums to 1
message_i = Σ_j weight[i, j] · val_j                     heads concatenated back to 32
h_i ← LayerNorm( h_i + ELU(message_i) )                  residual connection
```

Attention dropout 0.3 is applied to the weights during training. GATv2 is used instead of the original GAT because the nonlinearity comes **before** the dot product with `a`, so the ranking of neighbours can depend on the sensor doing the looking ("dynamic attention").

**Parameter count (3 classes): 14,755**

| part | parameters |
|---|---|
| encoder (256 × 32 + 32) | 8,224 |
| GAT layer 1 (3 × 32 × 32 + 4 × 8 + LayerNorm 64) | 3,168 |
| GAT layer 2 | 3,168 |
| classifier (64 × 3 + 3) | 195 |

(2 classes: 14,690. 4 classes: 14,820.) The model is deliberately small: there are only 18–40 training runs per split, so a large network would simply memorise them.

### 5c. GAT on modal features (`gat_modal`)

The same network as 5b; only the input per sensor changes.

| | `gat` | `gat_modal` |
|---|---|---|
| input per sensor | 256-point FRF curve | 16 numbers: this sensor's response at the 8 modes (its mode-shape values) + the run's 8 natural frequencies (the same on every sensor) |
| input shape | (B, 55, 256) | (B, 55, 16) |
| scaling | already z-scored per run and sensor | each of the 16 features standardised with the mean and std of the **training runs only**, recomputed in every split |
| encoder | Linear(256 → 32) | Linear(16 → 32) |
| parameters (3 classes) | 14,755 | **7,075** (encoder 544; 2 classes 7,010, 4 classes 7,140) |

Idea: the modal features say *how* each sensor's vibration changed, and graph attention lets each sensor compare its change with its neighbours'. A mass shows up as a local pattern of mode-shape change, which is the "where" information.

---

## 6. Training the GAT — `src/hawk/train.py`

| setting | value | why |
|---|---|---|
| loss | cross-entropy with class weights `n / (n_classes × count)` | imbalanced classes (detect: 5 vs 27) |
| optimizer | AdamW, lr 1e-3, weight decay 1e-3 | standard; weight decay limits overfitting |
| batch size | 8 runs | small data; several updates per epoch |
| max epochs | 200 | |
| early stopping | stop after 30 epochs without improvement in validation loss; restore the best weights (deep copy) | |
| validation set | 20 % of the training runs, stratified by class | |
| augmentation | Gaussian noise, std 0.05, added to the standardised inputs each batch | |
| dropout | 0.3 (encoder, attention weights, classifier) | |
| seed | `1000 × repeat + fold`, set for Python, NumPy and PyTorch | reproducible |
| hardware | CPU only; each fit uses 1 thread, and up to 14 fits run in parallel processes | |

All settings were fixed **before** looking at any test result. There is no hyperparameter search, so no test run can influence the settings.

---

## 7. Tasks, splits and metrics — `src/hawk/experiments.py`, `src/hawk/stats.py`

| task | runs used | classes | split | splits | train / test per split |
|---|---|---|---|---|---|
| `detect` | 32 burst-random runs | healthy 5, mass 27 | stratified 5-fold × 10 repeats | 50 | ~25 / ~7 |
| `locate` | 27 mass runs | CTE 9, RLE 9, TLE 9 | stratified 3-fold × 10 repeats | 30 | 18 / 9 |
| `locate_new_mass` | 27 mass runs | CTE, RLE, TLE | leave one mass level out | 3 | 18 / 9 |
| `all_runs` | all 48 | healthy 21, CTE 9, RLE 9, TLE 9 | stratified 6-fold × 10 repeats | 60 | 40 / 8 |

- **`detect`** uses only burst-random runs, so the excitation type is the same in both classes.
- **`locate_new_mass`**: each location has 3 masses (level 0 = lightest, 2 = heaviest). Fold *k* trains on the other two levels at every location and tests on level *k*. So the test mass was never seen in training.
- **Metrics:** balanced accuracy (mean of per-class recall) and macro-F1, computed per repeat, reported as **mean ± std over repeats**.
- Every model sees exactly the same splits.

---

## 8. Confound check — `scripts/confound_check.py`

PCA(5) + logistic regression with leave-one-out, on raw response spectra and on the FRF:

1. Among the 21 healthy runs only, predict sweep vs burst random → **1.00** balanced accuracy for both inputs: the features encode the excitation type.
2. Train healthy-vs-damaged **without** the 5 burst-random healthy runs, then test on them → **0 of 5** called healthy: the model learned "burst random = damaged".
3. Healthy vs damaged on all 48 runs → **1.00** with raw spectra. A perfect score from a 5-component linear model is a warning sign here, not a success: tests 1 and 2 show the excitation type can produce it.

This is why `detect` uses burst-random runs only.

Output: `results/confound_check.md`.

---

## 9. Reproducing

```bash
pip install -r requirements.txt
python -m pytest -q                                    # 15 offline tests on synthetic data
python scripts/inspect_h5.py data/hawk/BR_AR_01.hdf5   # file layout
python scripts/confound_check.py --data-dir data/hawk
python scripts/run_experiments.py --data-dir data/hawk # all models, all tasks
```

Outputs: `results/summary.md` (scores), `results/modes.md` (natural frequencies per class), `results/predictions.csv` (every prediction, with run file name, repeat and fold).

