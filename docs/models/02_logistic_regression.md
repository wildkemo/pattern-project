# Softmax Logistic Regression (Custom)

**Model ID:** `logistic_regression` · **Track:** From scratch (NumPy/SciPy) · **Parameters:** `1,400,028` · **Source:** [custom_logreg.py](../../src/models/custom_logreg.py), [vectorizer.py](../../src/data/vectorizer.py), [train_classical.py](../../scripts/train_classical.py)

## 1. Design Choices & Why

| Choice | Why |
| --- | --- |
| Single-label GoEmotions (`simplified`, 28 classes) | Keeps the task a clean 28-way classification problem across all 8 models (36,308 train / 4,548 val / 4,590 test after dropping multi-label rows). |
| Light text normalization (clean HTML/control chars, map URLs and Reddit handles to `<URL>`/`<USER>`/`<SUBREDDIT>`, keep punctuation & emojis) | Strips Reddit noise while keeping emotional signals like `!!!`, `???`, and emojis. |
| Custom TF-IDF vectorizer (lowercased, unigrams + bigrams, `min_df=2`, top `50,000` terms, sublinear TF, smooth IDF, L2 norm) | Built from scratch without scikit-learn; captures key words and two-word phrases while normalizing comment length. |
| Discriminative softmax model over generative NB | Learns weights for all 28 emotions *together* to separate the right label from competing emotions instead of assuming words are independent. |
| `balanced_sqrt` class weighting | Strongly boosts rare emotions (e.g. `grief` weight `3.31` vs. `neutral` `0.18`, an `18.13×` gap) to improve Macro-F1 without letting extreme inverse-frequency weights destabilize training. |
| No label smoothing (`0.0`) + light L2 weight decay (`1e-5`) | Keeps sharp probability separation across the 28 sparse linear classes while preventing individual word weights from exploding. |
| Custom mini-batch Adam + cosine LR decay | Handles sparse, high-dimensional text gradients faster and more reliably than plain SGD, while smoothly lowering step size toward the end. |
| Early stopping on validation Macro-F1 (`patience = 6`) | Stops overfitting and directly optimizes the imbalanced-class metric rather than raw accuracy or loss. |

## 2. How It Operates

1. The comment is lightly cleaned, lowercased, and converted into a sparse 50,000-slot TF-IDF vector (11,095 unigrams, 38,905 bigrams).
2. A single linear layer stores a `50,000 x 28` weight table plus `28` bias offsets (no hidden layers).
3. For each emotion, it sums the weights of the comment's active terms (scaled by TF-IDF value) and adds the emotion's bias to get 28 raw scores.
4. Standard softmax (no extra temperature calibration) converts those scores into probabilities summing to 1, and the highest probability wins.

## 3. Training Procedure

- **Data:** Vectorizer fit and weights initialized to zero on the 36,308 training comments (`seed = 42`, shuffled every epoch).
- **Objective:** `balanced_sqrt`-weighted multiclass cross-entropy with L2 weight decay (`1e-5` on weights only, not biases).
- **Optimizer & schedule:** From-scratch mini-batch Adam, `batch_size = 256` (~142 updates/epoch), initial `lr = 0.02`, cosine decay down to 5% of initial LR over a 40-epoch schedule.
- **Stopping & selection:** Evaluated validation Macro-F1 every epoch on the 4,548 val rows. Stopped early at **epoch `30` of `40`** (no >`0.0001` gain for 6 epochs) and restored the best weights.
- **Runtime:** **`85.92 s`** total (including TF-IDF fit) using NumPy/SciPy on CPU (host environment reported `GPU (NVIDIA L4)`).

## 4. Evaluation Results

Tested on the 4,590 single-label test comments (`artifacts/logistic_regression/metrics.json`):

| Accuracy | Macro F1 | Weighted F1 | Top-3 Acc | CPU Latency (200-sample avg) |
| ---: | ---: | ---: | ---: | ---: |
| `0.5649` | `0.4068` | `0.5485` | `0.8157` | `0.942 ms/sample` |

- **Strongest (F1):** `gratitude` (`0.9044`), `love` (`0.8107`), `amusement` (`0.7548`), `remorse` (`0.6882`), `neutral` (`0.6466`).
- **Weakest (F1):** `grief` (`0.0000`, 2 test rows), `pride` (`0.0000`, 7 test rows), `relief` (`0.0000`, 7 test rows), `nervousness` (`0.1250`), `disappointment` (`0.1746`).
