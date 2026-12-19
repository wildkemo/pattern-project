# Multinomial / Complement Naive Bayes (Custom)

**Model ID:** `naive_bayes` · **Track:** From scratch (NumPy/SciPy) · **Parameters:** `1,400,028` · **Source:** [custom_nb.py](../../src/models/custom_nb.py), [vectorizer.py](../../src/data/vectorizer.py), [train_classical.py](../../scripts/train_classical.py)

## 1. Design Choices & Why

| Choice                                                                                                                                        | Why                                                                                                                                                                                                          |
| --------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| Single-label GoEmotions (`simplified`, 28 classes)                                                                                            | Keeps the task a clean 28-way classification problem across all 8 models (36,308 train / 4,548 val / 4,590 test after dropping multi-label rows).                                                            |
| Light text normalization (clean HTML/control chars, map URLs and Reddit handles to `<URL>`/`<USER>`/`<SUBREDDIT>`, keep punctuation & emojis) | Removes platform noise while keeping emotional cues like `!!!`, `???`, and emojis.                                                                                                                           |
| Custom TF-IDF vectorizer (lowercased, unigrams + bigrams, `min_df=2`, top `50,000` terms, sublinear TF, smooth IDF, L2 norm)                  | Built from scratch without scikit-learn; captures short emotional phrases (like `thank you` or `not happy`), dampens repeated words, boosts rarer terms, and puts short and long comments on the same scale. |
| Complement Naive Bayes over standard Multinomial NB                                                                                           | Standard NB leans heavily toward huge classes like `neutral` (35.3% of train). Estimating weights from every class *outside* the target reduces that bias and won validation Macro-F1.                       |
| Laplace smoothing `alpha = 0.25`                                                                                                              | Prevents unseen or rare terms from creating zero probabilities or extreme weights.                                                                                                                           |
| Class priors disabled (`prior_power = 0.0`)                                                                                                   | Stops the 328.8× frequency gap (`neutral`: 12,823 vs. `grief`: 39) from dominating scores; chosen by validation tuning.                                                                                      |
| Per-class L1 normalization of complement weights                                                                                              | Keeps classes with different total document counts on a comparable score scale.                                                                                                                              |
| Post-hoc temperature scaling (`T = 0.0133`)                                                                                                   | Fixes over-flat softmax probabilities without changing which emotion wins.                                                                                                                                   |

## 2. How It Operates

1. The comment is lightly cleaned, lowercased, and turned into a sparse 50,000-slot TF-IDF vector (11,095 unigrams, 38,905 bigrams).
2. Each of the 28 emotions holds one learned weight per term. Those weights reflect how rare each term is **outside** that emotion — terms rarely used elsewhere act as strong positive evidence for it.
3. For a new comment, the model adds up the weights of the terms that appear in it for each of the 28 emotions (ignoring class frequency priors since `prior_power = 0.0`).
4. The 28 scores pass through a temperature-scaled softmax (`T = 0.0133`) to produce probabilities summing to 1, and the highest-scoring emotion is returned.

## 3. Training Procedure

- **Data:** Fit both the TF-IDF vectorizer and model strictly on the 36,308 training comments (`seed = 42`).
- **Learning method:** Closed-form counting across the training matrix (no epochs, no gradient descent, no class-weight loss multipliers).
- **Tuning:** Grid search over 32 combinations on validation Macro-F1 (`use_complement` in `[false, true]`, `alpha` in `[0.1, 0.25, 0.5, 1.0]`, `prior_power` in `[0.0, 0.25, 0.5, 1.0]`). Best: `use_complement = true`, `alpha = 0.25`, `prior_power = 0.0` (val Macro-F1 = **`0.3982`**).
- **Calibration:** Tuned softmax temperature on the 4,548 validation comments by minimizing negative log-likelihood (`T = 0.0133`).
- **Runtime:** **`5.73 s`** total (including TF-IDF fit, grid search, and calibration) using NumPy/SciPy on CPU (host environment reported `GPU (NVIDIA L4)`).

## 4. Evaluation Results

Tested on the 4,590 single-label test comments (`artifacts/naive_bayes/metrics.json`):

| Accuracy | Macro F1 | Weighted F1 | Top-3 Acc | CPU Latency (200-sample avg) |
| ---: | ---: | ---: | ---: | ---: |
| `0.4980` | `0.3876` | `0.4846` | `0.6969` | `2.103 ms/sample` |

- **Strongest (F1):** `gratitude` (`0.7484`), `love` (`0.6910`), `fear` (`0.5984`), `remorse` (`0.5941`), `amusement` (`0.5784`).
- **Weakest (F1):** `grief` (`0.0000`, 2 test rows), `relief` (`0.0000`, 7 test rows), `disappointment` (`0.2000`), `annoyance` (`0.2222`), `pride` (`0.2222`, 7 test rows).
