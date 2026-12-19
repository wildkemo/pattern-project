# Multinomial / Complement Naive Bayes

**Model ID:** `naive_bayes` · **Track:** From scratch · **Parameters:** `1,400,028`

## 1. Design Choices & Why

| Choice | Why |
| --- | --- |
| Single-label GoEmotions (`simplified`, 28 classes) | Keeps the task a clean 28-way classification problem across all 8 models (36,308 train / 4,548 val / 4,590 test). |
| Light text cleanup (keep punctuation, emojis, map URLs/handles to placeholders) | Removes Reddit noise while preserving emotional signals like `!!!`, `???`, and emojis. |
| TF-IDF with unigrams + bigrams (lowercased, `min_df=2`, top 50,000 terms) | Captures both key words and short phrases (like `thank you` or `not happy`), down-weights common words, dampens repeated words, and puts short and long comments on the same scale. |
| Complement Naive Bayes instead of standard Multinomial NB | Standard NB favors huge classes like `neutral` (35.3% of train). Learning from every comment *outside* each class reduces that bias and scored higher on validation Macro-F1. |
| Laplace smoothing (`alpha = 0.25`) | Prevents unseen or rare words from producing zero probabilities or extreme weights. |
| Equal class priors (`prior_power = 0.0`) | Stops the 328.8× frequency gap (`neutral`: 12,823 vs. `grief`: 39) from drowning out rare emotions. |
| Per-class L1 normalization | Keeps scores comparable across emotions even though their complement pools differ in size. |
| Post-hoc temperature scaling (`T = 0.0133`) | Adjusts raw score sharpness so output probabilities reflect actual confidence without changing which emotion wins. |

## 2. How This Type of Model Learns

Naive Bayes is a **generative, counting-based** learner. Rather than iteratively adjusting weights to fix mistakes, it learns by summarizing the statistical footprint of the training data in a single pass.

- It assumes every word or phrase contributes **independently** to the final decision (the "naive" assumption), ignoring word order and context.
- In the **Complement** variant used here, each emotion learns by looking at the **opposite pool** — all comments belonging to the other 27 emotions. Words that rarely appear outside a given emotion become its strongest positive clues.
- Because learning is just aggregated counting plus smoothing, it cannot capture subtle interactions between words, but it is extremely fast and resistant to noisy training dynamics.

## 3. How It Operates

1. The comment is lightly cleaned, lowercased, and represented as a TF-IDF vector over the 50,000 learned words and two-word phrases (11,095 unigrams, 38,905 bigrams).
2. For each of the 28 emotions, the model checks which terms are present and adds up their learned complement weights (weighted by how important each term is in that comment).
3. All emotions start on equal footing because class frequency priors are turned off.
4. A temperature-scaled softmax converts the 28 total scores into probabilities summing to 1, and the highest-scoring emotion is predicted.

## 4. Training Procedure

- **Data:** Both the TF-IDF vocabulary and the emotion term weights were learned strictly from the 36,308 single-label training comments.
- **Method:** Direct one-pass statistical estimation (no epochs, no gradient descent, no iterative error correction).
- **Tuning:** Compared 32 combinations of standard vs. complement NB, smoothing strength (`0.1` to `1.0`), and prior strength (`0.0` to `1.0`) using validation Macro-F1. Complement NB with `alpha = 0.25` and `prior_power = 0.0` won (val Macro-F1 = **`0.3982`**).
- **Calibration & runtime:** Fit the softmax temperature (`0.0133`) on the 4,548 validation comments. Total training time including feature extraction, tuning, and calibration was **`5.73 s`**.

## 5. Evaluation Results

Tested on the 4,590 single-label test comments (`artifacts/naive_bayes/metrics.json`):

| Accuracy | Macro F1 | Weighted F1 | Top-3 Acc | CPU Latency |
| ---: | ---: | ---: | ---: | ---: |
| `0.4980` | `0.3876` | `0.4846` | `0.6969` | `2.103 ms/sample` |

- **Strongest (F1):** `gratitude` (`0.7484`), `love` (`0.6910`), `fear` (`0.5984`), `remorse` (`0.5941`), `amusement` (`0.5784`).
- **Weakest (F1):** `grief` (`0.0000`, 2 test rows), `relief` (`0.0000`, 7 test rows), `disappointment` (`0.2000`), `annoyance` (`0.2222`), `pride` (`0.2222`, 7 test rows).
