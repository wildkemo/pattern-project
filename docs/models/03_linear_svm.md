# Linear SVM (One-vs-Rest Squared Hinge)

**Model ID:** `linear_svm` · **Track:** From scratch · **Parameters:** `1,400,028`

## 1. Design Choices & Why

| Choice | Why |
| --- | --- |
| Single-label GoEmotions (`simplified`, 28 classes) | Keeps the task a clean 28-way classification problem across all 8 models (36,308 train / 4,548 val / 4,590 test). |
| Light text cleanup (keep punctuation, emojis, map URLs/handles to placeholders) | Removes Reddit noise while preserving emotional signals like `!!!`, `???`, and emojis. |
| TF-IDF with unigrams + bigrams (lowercased, `min_df=2`, top 50,000 terms) | Captures key words and short phrases while normalizing comment length across short and long texts. |
| One-vs-Rest maximum-margin objective (squared hinge loss) | Pushes each emotion safely away from the other 27 by a clear margin, ignores already-easy examples, and penalizes large margin violations more strongly than small ones. |
| Mild class weighting (`balanced_pow_0.25`) | Boosts rare emotions (`grief` weighs `4.26×` more than `neutral`) gently enough to avoid flooding predictions with false positives on frequent classes. |
| L2 margin regularization (`5e-5`) | Keeps decision boundaries wide and discourages overfitting to rare phrases. |
| Adaptive mini-batch optimization (Adam) + cosine LR decay | Efficiently optimizes all 28 separating boundaries together on sparse text features. |
| Early stopping on validation Macro-F1 (`patience = 6`) | Stops overfitting early and preserves the checkpoint with the best balanced performance. |
| Post-hoc temperature scaling (`T = 0.2532`) | SVMs produce raw margins rather than probabilities; scaling converts margins into well-calibrated probabilities without changing predictions. |

## 2. How This Type of Model Learns

A Linear SVM is a **discriminative, margin-driven** learner. Unlike Logistic Regression — which keeps trying to push probabilities closer and closer to 100% even on easy examples — an SVM cares about drawing the **widest, safest dividing line** between each emotion and everything else.

- It treats the problem as 28 side-by-side yes/no contests: "is this comment `anger`, or one of the other 27 emotions?"
- Once a training comment sits comfortably on the right side of the margin boundary, it produces **zero error** and stops pulling on the weights.
- Only **borderline or misclassified comments** (the hardest cases near the boundary) drive weight updates, and squaring the violation makes big mistakes matter far more than small slips.
- Like the other TF-IDF models, it relies purely on linear combinations of words and bigrams, so it cannot model full sentence structure.

## 3. How It Operates

1. The comment is lightly cleaned, lowercased, and represented as a TF-IDF vector over the 50,000 learned words and two-word phrases (11,095 unigrams, 38,905 bigrams).
2. Each of the 28 emotions defines a linear boundary (one weight per term plus a bias).
3. The model measures how far the comment falls on the positive or negative side of all 28 boundaries (producing 28 raw decision margins).
4. A temperature-scaled softmax (`T = 0.2532`) converts those margins into probabilities summing to 1, and the emotion with the highest margin wins.

## 4. Training Procedure

- **Data:** Feature vocabulary and weights were learned from the 36,308 training comments, starting all weights at zero.
- **Objective:** `balanced_pow_0.25`-weighted One-vs-Rest squared hinge loss plus L2 regularization (`5e-5` on weights).
- **Optimization:** Mini-batch Adam (batch size `256`), starting learning rate `0.01` with cosine decay toward 5% over up to `40` epochs.
- **Stopping, calibration & runtime:** Stopped early on validation Macro-F1 at **epoch `16` of `40`** (restoring the best weights), then fit the softmax temperature (`0.2532`) on validation comments. Total time was **`57.92 s`**.

## 5. Evaluation Results

Tested on the 4,590 single-label test comments (`artifacts/linear_svm/metrics.json`):

| Accuracy | Macro F1 | Weighted F1 | Top-3 Acc | CPU Latency |
| ---: | ---: | ---: | ---: | ---: |
| `0.5736` | `0.4256` | `0.5516` | `0.7906` | **`0.922 ms/sample`** (fastest measured) |

- **Strongest (F1):** `gratitude` (`0.9109`), `love` (`0.7874`), `amusement` (`0.7413`), `remorse` (`0.6863`), `neutral` (`0.6562`).
- **Weakest (F1):** `grief` (`0.0000`, 2 test rows), `relief` (`0.0000`, 7 test rows), `annoyance` (`0.1685`), `realization` (`0.1724`), `pride` (`0.2000`, 7 test rows).
