# Linear SVM — One-vs-Rest Squared Hinge (Custom)

- **Model ID:** `linear_svm`
- **Track:** Built from scratch (NumPy + SciPy, custom margin loss, gradients, and Adam optimizer)
- **Parameters:** `1,400,028` (a `50,000 x 28` weight matrix plus `28` bias terms)
- **Seed:** `42`
- **Source files:** [custom_svm.py](../../src/models/custom_svm.py), [base.py](../../src/models/base.py), [vectorizer.py](../../src/data/vectorizer.py), [preprocess.py](../../src/data/preprocess.py), [train_classical.py](../../scripts/train_classical.py)
- **Artifacts:** `artifacts/linear_svm/`

---

## 1. Data & Preprocessing

### Dataset
- **Source:** `google-research-datasets/go_emotions` (`simplified` version) — Reddit comments labeled with 28 emotions (`admiration`, `amusement`, `anger`, `annoyance`, `approval`, `caring`, `confusion`, `curiosity`, `desire`, `disappointment`, `disapproval`, `disgust`, `embarrassment`, `excitement`, `fear`, `gratitude`, `grief`, `joy`, `love`, `nervousness`, `optimism`, `pride`, `realization`, `relief`, `remorse`, `sadness`, `surprise`, `neutral`).
- **Filtering:** Only comments with **exactly one** label were kept. Multi-label rows and rows left empty after cleaning were dropped.

| Split | Raw Rows | Kept Rows | Dropped | Retention | `neutral` Share |
| --- | ---: | ---: | ---: | ---: | ---: |
| Train | 43,410 | 36,308 | 7,102 | 83.64% | 12,823 (35.32%) |
| Val | 5,426 | 4,548 | 878 | 83.82% | 1,592 (35.00%) |
| Test | 5,427 | 4,590 | 837 | 84.58% | 1,606 (34.99%) |
| **Total** | **54,263** | **45,446** | **8,817** | **83.75%** | **16,021 (35.25%)** |

- **Imbalance:** In training, `neutral` has 12,823 examples while `grief` has only 39 (`328.8x` gap). Other rare classes are `pride` (51), `nervousness` (85), and `relief` (88). On the test set, `grief` only has 2 examples, `pride` has 7, and `relief` has 7.

### Text Cleaning (shared across all 8 models)
- HTML entities are decoded, and invisible control/zero-width characters are removed.
- Links become `<URL>`, Reddit usernames become `<USER>`, and subreddit mentions become `<SUBREDDIT>`.
- Extra whitespace is collapsed and trimmed.
- Expressive punctuation (`!!!`, `???`), emojis, and symbols are preserved.

### Turning Text into Features (`CustomTfidfVectorizer`, fit on train only)
- Text is **lowercased** for the classical models.
- The tokenizer keeps special placeholders, words with contractions (`don't`), repeated `!`/`?`, and individual emojis/symbols.
- Extracts **unigrams and bigrams**, drops anything seen in fewer than `2` comments, and keeps the top **`50,000`** entries (**11,095 unigrams**, **38,905 bigrams**).
- Uses dampened term counts (sublinear TF), boosts rarer terms across comments (smooth IDF), and normalizes each comment vector to unit length (L2).

---

## 2. How the Model Operates

A linear maximum-margin classifier trained in a **One-vs-Rest** setup. It behaves like 28 separate yes/no emotion detectors trained side by side on the exact same 50,000-slot TF-IDF features.

- **What it learns:** A weight matrix of size `50,000 x 28` and `28` bias numbers, all starting at zero. Each column defines a linear boundary separating "this emotion" from "all other 27 emotions."
- **How it predicts a comment:**
  1. Convert the comment into a sparse 50,000-slot TF-IDF vector.
  2. Multiply by the weight matrix and add the bias to get 28 raw **decision margins** — positive means the model leans toward that emotion, negative means away from it.
  3. Because SVMs output margins rather than probabilities, those scores are passed through a temperature-scaled softmax (`temperature = 0.2532`) to produce usable confidence scores that add up to 1.
  4. Pick the emotion with the highest margin (which is always the same as the highest probability).

Because it focuses on pushing each comment safely past the margin boundary (and stops penalizing easy examples once they're far enough on the right side), it is the **strongest of the three classical models** here — though it still lacks sentence-level context beyond bigrams.

---

## 3. Training Procedure

- **Loss (squared hinge):** For every comment and every emotion, the true emotion has a target of `+1` and the other 27 emotions have a target of `-1`. If a score is already on the correct side by a margin of at least `1`, its loss is zero. If not, the violation is **squared** and added to the loss (making big mistakes hurt much more than tiny ones and keeping the gradient smooth).
- **Regularization:** Mild L2 weight decay (`5e-5`) is applied to the weight matrix (not biases) to keep the separating boundaries wide and prevent overfitting to rare phrases.
- **Handling class imbalance (`balanced_pow_0.25`):** Uses a gentler fourth-root inverse-frequency weight than Logistic Regression, normalized so the average weight is `1.0`.
  - Weight range: `neutral` = **`0.4502`**, `grief` = **`1.9170`** (**`4.26x`** gap). Other examples: `admiration` = `0.6640`, `relief` = `1.5641`, `pride` = `1.7926`.
- **Optimizer & updates:** Custom mini-batch Adam in NumPy (`seed = 42`, reshuffled each epoch, default `beta1 = 0.9`, `beta2 = 0.999`).
- **Batch size & learning rate:** Batch size **`256`** (~142 updates per epoch). Starts at learning rate **`0.01`** and decays along a cosine curve down to 5% over the 40-epoch schedule.
- **Early stopping:** Checks validation Macro-F1 after every epoch. Stops after **`6` epochs** without an improvement larger than `0.0001` and restores the best weights.
  - Configured max epochs: **`40`**
  - Actual epochs run: **`16`**
- **Probability calibration:** After training, a single softmax temperature (`0.2532`) is tuned on the validation set to minimize negative log-likelihood so the output probabilities match real accuracy without changing predictions.
- **Runtime & hardware:** Runs with NumPy/SciPy on CPU (the Colab host environment reported `GPU (NVIDIA L4)`). Total training time including TF-IDF fitting and calibration was **`57.92 s`**. Single-comment CPU latency averaged **`0.922 ms`** over 200 test samples (fastest of all measured models).

---

## 4. Test Evaluation Results

Measured on the 4,590 single-label test comments (`artifacts/linear_svm/metrics.json`):

| Metric | Score |
| --- | ---: |
| Accuracy | `0.5736` |
| Macro F1 | `0.4256` |
| Weighted F1 | `0.5516` |
| Top-3 Accuracy | `0.7906` |

- **Best emotions (F1):** `gratitude` (`0.9109`), `love` (`0.7874`), `amusement` (`0.7413`), `remorse` (`0.6863`), `neutral` (`0.6562`).
- **Worst emotions (F1):** `grief` (`0.0000`), `relief` (`0.0000`), `annoyance` (`0.1685`), `realization` (`0.1724`), `pride` (`0.2000`).
