# Bidirectional LSTM + Attention (Custom)

- **Model ID:** `bilstm`
- **Track:** Built from scratch (PyTorch, randomly initialized word embeddings — no pretrained weights)
- **Parameters:** `3,723,108`
- **Seed:** `42`
- **Source files:** [custom_bilstm.py](../../src/models/custom_bilstm.py), [base.py](../../src/models/base.py), [preprocess.py](../../src/data/preprocess.py), [train_bilstm.py](../../scripts/train_bilstm.py)
- **Artifacts:** `artifacts/bilstm/`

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

### Tokenization & Vocabulary (`WordVocab`, built on train only)
- Text is **lowercased** and split using the same token pattern as the classical models (keeps `<URL>`/`<USER>`/`<SUBREDDIT>`, contractions like `don't`, repeated `!`/`?`, and individual emojis/symbols).
- Words appearing fewer than `2` times are dropped and mapped to `<UNK>` (id `1`). Padding uses `<PAD>` (id `0`).
- Cap is `25,000` words, and the actual training vocabulary ended up at **`12,421` tokens** (including `<PAD>` and `<UNK>`).
- Every comment is padded or trimmed to **`96` tokens**. Almost nothing gets cut off:
  - Train median length = `15` tokens, 99th percentile = `32`, max = `485` (`2` comments truncated).
  - Val max = `42` (`0` truncated).
  - Test max = `92` (`0` truncated).

---

## 2. How the Model Operates

Unlike the bag-of-words models, this neural network reads comments **in order**, both **left-to-right and right-to-left**, so phrases like "not happy" or "I thought I'd hate it, actually loved it" can actually be understood in sequence.

### Step-by-step flow
1. **Word embeddings:** Each token ID is looked up in a learned 200-number vector table (trained from scratch, padding token fixed at zero). Dropout (`0.35`) is applied to reduce overfitting.
2. **2-layer Bidirectional LSTM:** Reads the sequence forward and backward across two stacked layers (`160` units per direction, so `320` combined outputs per word). Padding tokens are skipped internally via sequence packing so they don't pollute the memory state. Dropout (`0.35`) sits between the two LSTM layers.
3. **Dual pooling (how it summarizes the whole sentence into one vector):**
   - **Attention pooling (320 values):** A small scoring layer decides which words matter most emotionally and takes a weighted average of those words' hidden states (ignoring padding).
   - **Max pooling (320 values):** Picks the strongest activation value for each feature across all real words, catching sharp emotional keywords even inside longer comments.
   - Both summaries are concatenated into a single **640-value** sentence representation.
4. **Classifier head:** Passes that 640-value summary through dropout (`0.35`), a hidden linear layer (`640 -> 160`) with ReLU activation, lighter dropout (`0.175`), and a final linear layer (`160 -> 28`) to produce 28 emotion scores.
5. **Prediction:** Softmax converts the 28 scores into probabilities (no extra temperature scaling), and the highest one wins.

### Where the 3,723,108 parameters live
- Word embeddings (`12,421 x 200`): **2,484,200** (~67% of the model)
- Bi-LSTM layers (2 stacked bidirectional layers): **1,080,320**
- Attention layer: **51,520**
- Classifier MLP: **107,068**

---

## 3. Training Procedure

- **Loss:** Class-weighted cross-entropy with **label smoothing (`0.05`)**, which softens the one-hot targets slightly so the network doesn't become overconfident on noisy Reddit labels.
- **Handling class imbalance (`balanced_pow_0.25`):** Uses fourth-root inverse-frequency weighting normalized to mean `1.0`.
  - `neutral` = **`0.4502`**, `grief` = **`1.9170`** (**`4.26x`** gap). Other examples: `admiration` = `0.6640`, `relief` = `1.5641`, `pride` = `1.7926`.
- **Optimizer & regularization:** `AdamW` with learning rate **`0.001`**, weight decay **`0.0001`**, dropout (`0.35` / `0.175`), and gradient clipping at max norm `1.0` to prevent exploding gradients common in RNNs.
- **Batch size:** `64` for training (shuffled), `128` for validation.
- **Learning rate schedule:** `ReduceLROnPlateau` — cuts the learning rate in half whenever validation Macro-F1 fails to improve for `1` epoch.
- **Early stopping:** Stops if validation Macro-F1 doesn't improve by more than `0.0001` for **`5` consecutive epochs**, then restores the best checkpoint.
  - Max epochs: **`22`**
  - Actual epochs run: **`21`**
- **Runtime & hardware:** Trained on **`GPU (NVIDIA L4)`** in **`232.87 s`** (~3.9 min). CPU inference latency was not benchmarked during the GPU run.

---

## 4. Test Evaluation Results

Measured on the 4,590 single-label test comments (`artifacts/bilstm/metrics.json`):

| Metric | Score |
| --- | ---: |
| Accuracy | `0.5924` |
| Macro F1 | `0.4740` |
| Weighted F1 | `0.5822` |
| Top-3 Accuracy | `0.8227` |

Strongest from-scratch model by a clear margin (+4.8 Macro-F1 points over Linear SVM), showing the payoff of modeling word order and attention even without pretraining.

- **Best emotions (F1):** `gratitude` (`0.9159`), `love` (`0.8057`), `amusement` (`0.7990`), `remorse` (`0.6792`), `neutral` (`0.6659`).
- **Worst emotions (F1):** `grief` (`0.0000`), `relief` (`0.1667`), `realization` (`0.1912`), `annoyance` (`0.2647`), `disappointment` (`0.2685`).
