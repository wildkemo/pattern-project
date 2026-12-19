# Linear SVM — One-vs-Rest Squared Hinge (Custom)

**Model ID:** `linear_svm` · **Track:** From scratch (NumPy/SciPy) · **Parameters:** `1,400,028` · **Source:** [custom_svm.py](../../src/models/custom_svm.py), [vectorizer.py](../../src/data/vectorizer.py), [train_classical.py](../../scripts/train_classical.py)

## 1. Design Choices & Why

| Choice | Why |
| --- | --- |
| Single-label GoEmotions (`simplified`, 28 classes) | Keeps the task a clean 28-way classification problem across all 8 models (36,308 train / 4,548 val / 4,590 test after dropping multi-label rows). |
| Light text normalization (clean HTML/control chars, map URLs and Reddit handles to `<URL>`/`<USER>`/`<SUBREDDIT>`, keep punctuation & emojis) | Cleans Reddit artifacts while preserving emotional cues like `!!!`, `???`, and emojis. |
| Custom TF-IDF vectorizer (lowercased, unigrams + bigrams, `min_df=2`, top `50,000` terms, sublinear TF, smooth IDF, L2 norm) | Built from scratch without scikit-learn; captures key words and two-word phrases while normalizing comment length. |
| One-vs-Rest Linear SVM with squared hinge loss | Focuses on wide separating margins between each emotion and the other 27, stops pushing already-correct easy comments, and keeps gradients smooth via squaring. |
| Mild `balanced_pow_0.25` class weighting | Lifts rare emotions (`grief` `1.92` vs. `neutral` `0.45`, a `4.26×` gap) less aggressively than Logistic Regression, avoiding excessive false positives on frequent classes. |
| L2 regularization (`reg_lambda = 5e-5`) | Keeps decision boundaries wide and limits overfitting to rare bigrams. |
| Custom mini-batch Adam + cosine LR decay | Trains all 28 hyperplanes jointly over sparse matrices efficiently with smoothly shrinking updates. |
| Early stopping on validation Macro-F1 (`patience = 6`) | Stops overfitting early and selects the checkpoint with the best balanced emotion performance. |
| Post-hoc temperature scaling (`T = 0.2532`) | SVMs output raw margins rather than probabilities; tuning one scalar temperature on validation converts margins into calibrated probabilities without altering predictions. |

## 2. How It Operates

1. The comment is lightly cleaned, lowercased, and turned into a sparse 50,000-slot TF-IDF vector (11,095 unigrams, 38,905 bigrams).
2. A single linear layer stores 28 hyperplanes (`50,000 x 28` weights plus `28` biases) — one "this emotion vs. all others" boundary per class.
3. For a new comment, the model computes 28 raw decision margins (positive = leaning toward that emotion, negative = leaning away).
4. A temperature-scaled softmax (`T = 0.2532`) turns those margins into probabilities summing to 1, and the emotion with the highest margin wins.

## 3. Training Procedure

- **Data:** Vectorizer fit and weights initialized to zero on the 36,308 training comments (`seed = 42`, shuffled every epoch).
- **Objective:** `balanced_pow_0.25`-weighted One-vs-Rest squared hinge loss (penalizes any score not past the `+1` / `-1` margin) plus L2 weight regularization (`5e-5` on weights only).
- **Optimizer & schedule:** From-scratch mini-batch Adam, `batch_size = 256` (~142 updates/epoch), initial `lr = 0.01`, cosine decay down to 5% over a 40-epoch schedule.
- **Stopping & selection:** Evaluated validation Macro-F1 every epoch on the 4,548 val rows. Stopped early at **epoch `16` of `40`** (no >`0.0001` gain for 6 epochs) and restored the best weights.
- **Calibration:** Fit softmax temperature `T = 0.2532` on validation negative log-likelihood.
- **Runtime:** **`57.92 s`** total (including TF-IDF fit and calibration) using NumPy/SciPy on CPU (host environment reported `GPU (NVIDIA L4)`).

## 4. Evaluation Results

Tested on the 4,590 single-label test comments (`artifacts/linear_svm/metrics.json`):

| Accuracy | Macro F1 | Weighted F1 | Top-3 Acc | CPU Latency (200-sample avg) |
| ---: | ---: | ---: | ---: | ---: |
| `0.5736` | `0.4256` | `0.5516` | `0.7906` | **`0.922 ms/sample`** (fastest measured) |

- **Strongest (F1):** `gratitude` (`0.9109`), `love` (`0.7874`), `amusement` (`0.7413`), `remorse` (`0.6863`), `neutral` (`0.6562`).
- **Weakest (F1):** `grief` (`0.0000`, 2 test rows), `relief` (`0.0000`, 7 test rows), `annoyance` (`0.1685`), `realization` (`0.1724`), `pride` (`0.2000`, 7 test rows).
