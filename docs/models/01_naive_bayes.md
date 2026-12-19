# Multinomial / Complement Naive Bayes (Custom)

- **Model ID:** `naive_bayes`
- **Track:** Built from scratch (NumPy + SciPy, no scikit-learn estimator)
- **Selected variant:** Complement Naive Bayes (`use_complement: true`)
- **Parameters:** `1,400,028` (a `28 x 50,000` weight table plus `28` class log-priors)
- **Seed:** `42`
- **Source files:** [custom_nb.py](../../src/models/custom_nb.py), [vectorizer.py](../../src/data/vectorizer.py), [preprocess.py](../../src/data/preprocess.py), [train_classical.py](../../scripts/train_classical.py)
- **Artifacts:** `artifacts/naive_bayes/`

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

- **Imbalance:** The dataset is heavily skewed. In training, `neutral` has 12,823 examples while `grief` has only 39 (`328.8x` gap). Other rare classes are `pride` (51), `nervousness` (85), and `relief` (88). On the test set, `grief` only has 2 examples, `pride` has 7, and `relief` has 7.

### Text Cleaning (shared across all 8 models)
Before converting text to numbers, every comment goes through the same light cleanup:
- HTML entities are decoded (like `&amp;` -> `&`).
- Invisible control and zero-width characters are removed.
- Links become `<URL>`, Reddit usernames become `<USER>`, and subreddit mentions become `<SUBREDDIT>`.
- Extra whitespace is collapsed and trimmed.
- Expressive punctuation (`!!!`, `???`), emojis, and symbols are kept on purpose because they carry emotion.

### Turning Text into Features (`CustomTfidfVectorizer`, fit on train only)
- Text is **lowercased** for the classical models.
- The tokenizer keeps special placeholders (`<URL>`, `<USER>`, `<SUBREDDIT>`), words with contractions (`don't`), repeated `!`/`?`, and individual emojis/symbols.
- It extracts **single words (unigrams) and two-word phrases (bigrams)**, drops anything appearing in fewer than `2` comments, and keeps the top **`50,000`** most frequent entries (**11,095 unigrams** and **38,905 bigrams**).
- Repeated words inside the same comment get dampened (sublinear term frequency) so saying a word 10 times doesn't count 10 times as much.
- Rare terms across the dataset get boosted more than common words (smooth IDF weighting).
- Each comment's vector is scaled to unit length (L2 normalization) so long and short comments sit on the same scale.

---

## 2. How the Model Operates

Even though its display name says Multinomial Naive Bayes, validation tuning picked the **Complement Naive Bayes** version implemented inside the same class.

- **Core idea:** Instead of learning what words look typical *inside* each emotion, it learns what words look typical **everywhere else** (every comment *not* in that emotion). A word that rarely shows up outside `gratitude` becomes a strong positive signal for `gratitude`. This makes it much less biased toward huge classes like `neutral`.
- **What it stores:** One weight per `(emotion, term)` pair (`28 x 50,000 = 1,400,000` weights) plus `28` saved class log-priors.
- **How weights are built:**
  1. Add up the TF-IDF feature weights for all comments belonging to each emotion.
  2. For each emotion, subtract its totals from the overall dataset totals to get the counts for all *other* emotions.
  3. Add a small smoothing constant (`alpha = 0.25`) so unseen words don't cause zero probabilities or blow up.
  4. Take the negative log of those complement proportions, so terms that are rare outside an emotion get bigger positive weights.
  5. Normalize each emotion's weight row by its total magnitude (L1 normalization), then scale it back up by the vocabulary size (`50,000`) so the raw scores stay in a readable range.
- **How it predicts a comment:**
  1. Turn the comment into a 50,000-slot TF-IDF vector.
  2. For each of the 28 emotions, take a weighted sum of the active terms' weights. Because tuning set `prior_power = 0.0`, the saved class priors are ignored — every emotion starts on equal footing.
  3. Pass the 28 scores through a temperature-scaled softmax (`temperature = 0.0133`) to convert them into probabilities that add up to 1. The temperature only sharpens/softens confidence; it never changes which emotion wins.
  4. Pick the emotion with the highest score.

**Strengths & limits:** Very fast and handles class imbalance better than standard Multinomial NB, but it treats each word/bigram independently and ignores broader sentence order, sarcasm, and context.

---

## 3. Training Procedure

- **No epochs or gradient descent:** Naive Bayes learns directly by counting feature totals across the training set in one pass.
- **Grid search on validation Macro-F1:** 32 combinations were tested:
  - Variant: standard vs. complement -> **`complement` (`true`)** won
  - Smoothing `alpha`: `0.1`, `0.25`, `0.5`, `1.0` -> **`0.25`** won
  - Prior strength `prior_power`: `0.0`, `0.25`, `0.5`, `1.0` -> **`0.0`** won (priors turned off)
  - Best validation Macro-F1: **`0.3982`**
- **Probability calibration:** After picking the winner, a single temperature value (`0.0133`) was tuned on the validation set to minimize negative log-likelihood, making the predicted probabilities better calibrated without changing the top class.
- **Runtime & hardware:** Runs with NumPy/SciPy on CPU (the Colab host environment reported `GPU (NVIDIA L4)` during execution). Total training time including TF-IDF fitting, grid search, and calibration was **`5.73 s`**. Single-comment CPU latency averaged **`2.103 ms`** over 200 test samples.

---

## 4. Test Evaluation Results

Measured on the 4,590 single-label test comments (`artifacts/naive_bayes/metrics.json`):

| Metric | Score |
| --- | ---: |
| Accuracy | `0.4980` |
| Macro F1 | `0.3876` |
| Weighted F1 | `0.4846` |
| Top-3 Accuracy | `0.6969` |

- **Best emotions (F1):** `gratitude` (`0.7484`), `love` (`0.6910`), `fear` (`0.5984`), `remorse` (`0.5941`), `amusement` (`0.5784`).
- **Worst emotions (F1):** `grief` (`0.0000`), `relief` (`0.0000`), `disappointment` (`0.2000`), `annoyance` (`0.2222`), `pride` (`0.2222`).
