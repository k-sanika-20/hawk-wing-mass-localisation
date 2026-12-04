# How this project works — in simple words

Read this top to bottom. Each part ends with a **Say it like this** line you can use in an interview.
For exact shapes, layer sizes, parameter counts and training settings, see [ARCHITECTURE.md](ARCHITECTURE.md).

---

## 1. The project in one sentence

I use vibration data from a real aircraft wing to find **if** extra mass was added, and **where** it was added.

**Say it like this:** "I detect and locate structural changes on an aircraft wing from vibration sensors, and I test it honestly against a simple baseline."

---

## 2. The data

- A real Hawk jet wing in a lab, shaken by a machine (a "shaker").
- **55 sensors** (accelerometers) on the wing measure how it vibrates.
- **48 tests** ("runs"). Each run is shaken 10 times and averaged.
- For each sensor we get a **FRF** (frequency response function): how much the wing moves at each frequency, for each newton of force. Big peaks in the FRF are the wing's **natural frequencies**.
- **"Damage" here is added mass.** In 27 runs, a mass (256 g up to 8.4 kg) was bolted at one of three places:
  - **CTE** – near the trailing edge
  - **RLE** – near the root, leading edge (the heaviest masses)
  - **TLE** – near the tip, leading edge
- 21 runs have no added mass (healthy).

**Memory cue:** *55 sensors, 48 runs, 3 places, mass not cracks.*

**Say it like this:** "The damage is simulated with added masses at three locations. That's common in structural testing because it changes the wing safely and repeatably."

---

## 3. A trap in this dataset (and how I avoided it)

When I checked the test conditions of every run, I found:

- Every run with added mass was shaken with **burst random** noise.
- Most healthy runs (16 of 21) were shaken with **sine sweeps**.

So a model can say "mass added" just by recognising **how the wing was shaken**. It does not need to see the mass at all.

I proved it with a simple check:
- From the features alone, a linear model tells sweep from burst random **100 %** of the time.
- I trained a model without the 5 healthy burst-random runs. It then called **all 5** of them "mass added".

So a high score on "healthy vs damaged over all runs" means little here. My fix: the detection task uses **only burst-random runs**, where both classes were shaken the same way.

**Memory cue:** *same shaking = fair test.*

**Say it like this:** "Before modelling, I checked the test conditions and found the excitation type differed between classes, a shortcut a model could learn. So I only compare runs with the same excitation, and I always report a simple baseline next to the deep model."

---

## 4. The physics idea (very short)

A vibrating structure is like a spring with a mass:

&nbsp;&nbsp;&nbsp;&nbsp;**natural frequency  ω = √(k / m)**

- k = stiffness, m = mass.
- **Add mass → m goes up → natural frequency goes down.**
- The drop is biggest for modes where the wing moves a lot **at the place where the mass is**.

So two things tell us about added mass:

1. **Natural frequencies** (where the FRF peaks are) → *is there extra mass, and how much?*
2. **Mode shapes** (how much each sensor moves at each peak) → *where is it?*

**Memory cue:** *frequency says how much, shape says where.*

**Say it like this:** "Added mass lowers natural frequencies, because omega equals root k over m. And the mode shape changes most near the mass, so that tells us the location."

---

## 5. Turning data into numbers (features)

**A. FRF curves** — for the baseline and the graph model
1. Take each sensor's FRF from 3 to 100 Hz. (The wing's modes are there. Below 5 Hz the data is noisy.)
2. Take the log (peaks are very tall, log makes them comparable).
3. Average neighbouring points down to 256 numbers per sensor.
4. Standardise each sensor's curve inside each run (mean 0, std 1).

**B. Modal features** — the physics features
1. Average all FRFs and find the 8 biggest peaks. These are the **8 reference modes** (about 4, 7, 17, 23, 27, 41, 49, 65 Hz). No labels are used for this.
2. For each run, find the peak again near each reference mode → **8 natural frequencies**.
3. At each peak, read how much each of the 55 sensors responds → **mode shapes** (8 × 55 numbers).

---

## 6. The five models

| model | input | idea in one line |
|---|---|---|
| **PCA + logistic regression** | FRF curves | Squeeze all curves into 5 numbers (PCA), then draw a straight-line boundary. The simple baseline. |
| **Frequency model** | 8 natural frequencies | Logistic regression on the peak frequencies only. Pure physics, very explainable. |
| **Modal model** | frequencies + mode shapes | Same, but also knows *which sensors move* at each mode. |
| **GAT** (graph attention network) | FRF curves + sensor graph | Each sensor looks at its nearest sensors and learns how much to listen to each one. |
| **GAT on modal features** | 16 numbers per sensor + sensor graph | The same GAT, but each sensor gets the physics features (8 frequencies + its 8 mode-shape values) instead of a raw curve. A test: does the graph add anything on top of good features? |

### How the GAT works (4 steps)
1. **Encoder:** each sensor's 256-number curve → 32 numbers.
2. **Graph attention (2 layers):** sensors are connected to their 6 nearest neighbours. Each sensor gives a **weight** to each neighbour (the weights add up to 1) and mixes in their information. The weights depend on the data — that is the "attention".
3. **Pooling:** average and max over all 55 sensors → one vector per run.
4. **Classifier:** one linear layer → class scores.

**Memory cue:** *encode → listen to neighbours (twice) → pool → classify.*

---

## 7. How I tested it (and why it is fair)

**Tasks**
- **Detect:** healthy vs added mass, using **only burst-random runs** (5 vs 27). No shortcut possible.
- **Locate:** CTE vs RLE vs TLE (27 runs, all burst random).
- **Locate a new mass:** train on two mass levels, test on the third one, which the model never saw. This checks the model learned **location**, not just one specific mass.
- **All runs (reference only):** healthy / CTE / RLE / TLE on all 48 runs. Reported for completeness, but its healthy class mixes sweep and burst runs, so it carries the shortcut.

**Rules**
- **Repeated splits:** the data is split into train/test many times (10 repeats) and I report **mean ± std**. With so few runs, one run moves the score by several points.
- **Balanced accuracy:** the average of the recall for each class. In "detect", always saying "added mass" would get 84 % plain accuracy but only 50 % balanced accuracy.
- **No tuning on test data:** all model settings are fixed before testing.
- **Per-run preprocessing:** each run is normalised on its own, so test runs never leak into training.

**Say it like this:** "I used repeated stratified cross-validation, balanced accuracy because the classes are imbalanced, and a leave-one-mass-level-out test to check generalisation."

---

## 8. Results

Scores are **balanced accuracy** (1.00 = perfect), mean ± std over 10 repeats.

| task | PCA baseline | frequency model | modal model | GAT | GAT on modal features |
|---|---|---|---|---|---|
| **Detect** (burst-random only) | 1.00 ± 0.01 | **1.00 ± 0.01** | 0.90 ± 0.00 | 0.99 ± 0.03 | 1.00 ± 0.01 |
| **Locate** (CTE / RLE / TLE) | 0.73 ± 0.07 | 0.88 ± 0.04 | **0.96 ± 0.03** | 0.88 ± 0.08 | 0.87 ± 0.05 |
| **Locate a new mass** | 0.70 | 0.78 | **0.96** | 0.93 | 0.78 |
| All runs, 4 classes (reference only) | 0.77 ± 0.04 | 0.89 ± 0.03 | 0.87 ± 0.03 | **0.96 ± 0.03** | 0.90 ± 0.04 |

### What the results mean (learn these 4 points)

1. **Frequencies tell "if".** The 8 natural frequencies alone detect added mass almost perfectly. Example: the 7.07 Hz mode drops to 6.79 Hz with mass at CTE.
2. **Shapes tell "where".** Adding mode shapes lifts localisation from 0.88 to **0.96**. Frequencies alone confuse locations, because a heavy mass in one place and a light mass in another can drop a frequency by the same amount.
3. **It works on a mass it never saw.** Trained on two mass levels, tested on the third: the modal model still gets 0.96. So it learned the location, not one specific mass.
4. **The GAT is a close second** (0.93 on the new mass) and the best model on the mixed all-runs task. With only 18 training runs, a simple model on good physics features wins.

### Is a GAT even useful here? (learn these 4 conclusions)

1. **Match the model to the data.** 27 runs and 55 fixed sensors is tiny data. Physics features plus a linear model is the right tool.
2. **The graph helps when the input is raw.** On the same FRF curves, the GAT gets 0.93 on a new mass and PCA gets 0.70. Letting each sensor share information with its neighbours is clearly better than squashing all curves together.
3. **Pooling throws away "where".** The GAT averages all 55 sensors into one vector before deciding. Given the *same* modal features as the modal model, it drops from 0.96 to 0.87 (locate) and 0.78 (new mass). The logistic regression keeps every sensor's value in its own column, so it knows *which* sensor changed. For localisation, a GAT should predict per sensor (node-level), not per run.
4. **Where a GAT really pays off:** large or changing sensor networks, sensors that fail, transferring a model to a different structure, and tasks where each node needs its own answer (traffic sensors, power grids, molecules, fraud between accounts).

**Say it like this:** "The GAT was a fair test, not decoration. It showed the graph helps when learning from raw signals, but graph-level pooling loses location, so for 27 runs on fixed sensors the physics features with a linear model were the better choice."

### Two honest caveats

- **Detection may be partly the date.** All 5 healthy burst-random runs were recorded on one day in January, and the mass runs in March–May. Temperature also shifts natural frequencies. So I do not claim a perfect detector.
- **The modal model misses one healthy run (BR_AR_01) in every split.** It was the lowest excitation level (0.4 V). That is why its detection score is 0.90 with no spread.

**Say it like this:** "Natural frequencies detect the added mass, but to locate it you need the mode shapes: that took localisation from 88 to 96 percent, and it held at 96 percent on a mass level the model never saw. The graph attention network came close at 93, but with 27 runs a simple model on physics features was best."

---

## 9. Engineering checks (each has an automatic test)

1. **Every layer is created in `__init__`.** A layer created inside `forward()` would be invisible to the optimizer and never train.
2. **The best checkpoint is a real copy.** `model.state_dict()` is a live reference that keeps changing as training continues, so it is saved with `copy.deepcopy(...)`.
3. **No tuning on test data.** All settings are fixed in advance; there is no search loop.
4. **Attention is real.** The test checks that attention weights change with the input, add up to 1, and are zero between sensors that are not neighbours.
5. **No leakage in preprocessing.** Changing one run must not change any other run's features.

All tests are in `tests/test_pipeline.py` and run on synthetic data, so they need no dataset.

---

## 10. Questions an interviewer may ask

**1. Walk me through your pipeline.**
"I load 48 HDF5 files. For each of 55 sensors I take the measured FRF and average the 10 repeats. Then two feature sets: FRF curves, which are log, 3 to 99 Hz, 256 bins, standardised; and modal features, which are 8 natural frequencies and the mode shapes at those peaks. Then five models, the same repeated splits for all, and balanced accuracy."

**2. What is an FRF?**
"Frequency response function. Acceleration divided by force, at each frequency. Peaks are the natural frequencies."

**3. Why did you average the complex FRF and not the magnitudes?**
"Averaging complex values keeps the phase, so random noise cancels out. Averaging magnitudes would keep the noise."

**4. Why log scale?**
"Resonance peaks are many times taller than the rest of the curve. Log makes small and large values comparable."

**5. Why 3 to 100 Hz?**
"The wing's main modes are between 4 and 65 Hz. Below 5 Hz the coherence is only about 0.1, so the data is unreliable there."

**6. How does the graph attention work?**
"Each sensor is connected to its 6 nearest sensors. For each neighbour the model computes a score from both sensors' features, turns the scores into weights with softmax, and takes a weighted sum of the neighbours' information. Two layers, 4 heads, then average and max pooling, then a linear classifier."

**7. Why GATv2 and not the original GAT?**
"In GATv2 the nonlinearity comes before the dot product, so the ranking of neighbours can depend on which sensor is looking. It is called dynamic attention."

**8. How many parameters, and why so few?**
"About 14,800 for the GAT on curves and about 7,100 on modal features. There are only 18 to 40 training runs per split, so a big model would just memorise them."

**9. Why did logistic regression beat the GAT at localisation?**
"Very small data, 27 runs. The modal features already contain the physics, frequencies and mode shapes, so a linear model is enough. The GAT has to learn those patterns from raw curves with only 18 examples."

**10. Is a graph network even sensible for sensor data? Where would you use one?**
"Yes, when the sensors' layout matters and the input is raw: on FRF curves the GAT beat PCA, 0.93 against 0.70 on a new mass. But my GAT pools all sensors into one vector, which throws away location. When I gave it the same physics features as the logistic regression, it dropped from 0.96 to 0.87. So for localisation I would predict per sensor instead. A GAT really pays off with large or changing sensor networks, failed sensors, transfer between structures, or node-level tasks like traffic, power grids, molecules or fraud."

**11. Why balanced accuracy?**
"Detection has 5 healthy and 27 mass runs. Always saying 'mass' gives 84 percent accuracy but only 50 percent balanced accuracy."

**12. How did you avoid data leakage?**
"Every run is normalised on its own. Scaling and PCA are fitted inside each training split. Settings are fixed in advance, with no tuning on test data. And there is a test that checks one run's change does not affect any other run's features."

**13. What was the biggest problem in the data?**
"The excitation type. All mass runs were burst random, but most healthy runs were sine sweeps. A model could learn the shaking, not the mass. I proved it, then used only burst-random runs for detection."

**14. What would you do next?**
"Get more healthy burst-random runs from different days to rule out temperature. Predict the size of the mass, not only its location. And test on real damage like stiffness loss."

---

## 11. 30-second pitch

"I worked on vibration data from a full-scale Hawk aircraft wing: 55 sensors and 48 tests, where mass was added at three locations. First I found a trap: the healthy and mass tests were shaken differently, so a model could cheat. I removed that by comparing only runs with the same excitation. Then I used physics: added mass lowers natural frequencies, and the mode shapes show where. A logistic regression on these modal features located the mass with 96 percent balanced accuracy, even for a mass level it never saw. A graph attention network over the sensor layout came close at 93 percent."
