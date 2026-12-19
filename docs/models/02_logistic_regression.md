# Softmax Logistic Regression (Custom)

- **Model ID:** `logistic_regression`
- **Track:** Built from scratch (NumPy + SciPy, custom forward pass, gradients, and Adam optimizer)
- **Parameters:** `1,400,028` (a `50,000 x 28` weight matrix plus `28` bias terms)
- **Seed:** `42`
- **Source files:** [custom_logreg.py](../../src/models/custom_logreg.py), [base.py](../../src/models/base.py), [vectorizer.py](../../src/data/vectorizer.py), [preprocess.py](../../src/data/preprocess.py), [train_classical.py](../../scripts/train_classical.py)
- **Artifacts:** `artifacts/logistic_regression/`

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

A single-layer linear classifier (no hidden layers). Every word and two-word phrase in the 50,000-entry vocabulary gets its own weight for each of the 28 emotions.

- **What it learns:** A weight matrix of size `50,000 x 28` and `28` bias numbers (one baseline offset per emotion), all starting at zero.
- **How it predicts a comment:**
  1. Convert the comment into a sparse 50,000-slot TF-IDF vector.
  2. For each emotion, multiply each active term's TF-IDF value by that term's learned weight, sum them up, and add the emotion's bias. This produces 28 raw scores (logits).
  3. Pass those 28 scores through a standard softmax (no extra temperature scaling) so they turn into probabilities that sum to 1.
  4. Pick the emotion with the highest probability.

Unlike Naive Bayes, all 28 emotions are trained **together** directly to separate the correct label from the 27 wrong ones, so overlapping words can be balanced across competing classes. It still cannot see long-range context or word order beyond bigrams.

---

## 3. Training Procedure

- **Loss:** Class-weighted multiclass cross-entropy (penalizes confident wrong predictions and rewards putting high probability on the true label), plus mild L2 weight decay (`1e-5`) on the weight matrix (not biases) to stop individual word weights from growing too large. Label smoothing is off (`0.0`).
- **Handling class imbalance (`balanced_sqrt`):** Rare emotions receive bigger loss weights using the square root of inverse class frequency, scaled so the average weight is `1.0`.
  - Weight range: `neutral` = **`0.1824`**, `grief` = **`3.3066`** (**`18.13x`** gap). Other examples: `admiration` = `0.3967`, `relief` = `2.2013`, `pride` = `2.8916`.
  - This pushes the model to pay much more attention to minority emotions than raw frequency would.
- **Optimizer & updates:** Custom mini-batch Adam written in NumPy (`seed = 42`, data reshuffled each epoch, default `beta1 = 0.9`, `beta2 = 0.999`). Uses sparse-matrix multiplication to compute gradients quickly without expanding the whole dataset into memory.
- **Batch size & learning rate:** Batch size **`256`** (~142 updates per epoch). Starts at learning rate **`0.02`** and smoothly decays down along a cosine curve to 5% of that value over the 40-epoch schedule.
- **Early stopping:** After each epoch, validation Macro-F1 is checked. Training stops if it hasn't improved by at least `0.0001` for **`6` consecutive epochs**, and the best weights are restored.
  - Configured max epochs: **`40`**
  - Actual epochs run: **`30`**
- **Runtime & hardware:** Runs with NumPy/SciPy on CPU (the Colab host environment reported `GPU (NVIDIA L4)`). Total training time including TF-IDF fitting was **`85.92 s`**. Single-comment CPU latency averaged **`0.942 ms`** over 200 test samples.

---

## 4. Test Evaluation Results

Measured on the 4,590 single-label test comments (`artifacts/logistic_regression/metrics.json`):

| Metric | Score |
| --- | ---: |
| Accuracy | `0.5649` |
| Macro F1 | `0.4068` |
| Weighted F1 | `0.5485` |
| Top-3 Accuracy | `0.8157` |

- **Best emotions (F1):** `gratitude` (`0.9044`), `love` (`0.8107`), `amusement` (`0.7548`), `remorse` (`0.6882`), `neutral` (`0.6466`).
- **Worst emotions (F1):** `grief` (`0.0000`), `pride` (`0.0000`), `relief` (`0.0000`), `nervousness` (`0.1250`), `disappointment` (`0.1746`).
