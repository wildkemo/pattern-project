# BERT-base (`bert-base-uncased`)

- **Model ID:** `bert`
- **Track:** Pretrained Transformer (fine-tuned via HuggingFace + PyTorch)
- **Base checkpoint:** `bert-base-uncased`
- **Parameters:** `109,503,772`
- **Seed:** `42`
- **Source files:** [hf_transformer.py](../../src/models/hf_transformer.py), [base.py](../../src/models/base.py), [preprocess.py](../../src/data/preprocess.py), [train_transformer.py](../../scripts/train_transformer.py)
- **Artifacts:** `artifacts/bert/`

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

### Tokenization (`BertTokenizer` / WordPiece)
- Splits text into subword pieces from a **`30,522`-token** vocabulary, so unfamiliar or misspelled words get broken into known chunks instead of becoming `<UNK>`.
- **Lowercases** all text (uncased model).
- Wraps each comment as `[CLS] tokens [SEP]`, padding or truncating to **`128` tokens** (BERT itself supports up to `512`).

---

## 2. How the Model Operates

BERT-base is a 12-layer bidirectional Transformer encoder pretrained on large text corpora to predict masked words and sentence relationships. Because it already understands grammar, negation, and general meaning, fine-tuning only needs to adapt those representations to our 28 emotions.

### Step-by-step flow
1. **Input embeddings:** Each token ID is combined with a learned **position embedding** (telling BERT where the word sits) and a **segment embedding** (always the same single segment here), all in `768` dimensions, followed by layer normalization and dropout (`0.1`).
2. **12 Transformer encoder layers:** Every layer runs **12-head self-attention** (so each word can directly look at every other word in the comment at the same time — both before and after it) followed by a feed-forward network (`768 -> 3,072 -> 768` with GELU activation), residual connections, layer normalization, and `0.1` dropout.
3. **Summary vector (`[CLS]` + pooler):** After layer 12, BERT takes the final `768`-number vector at the leading `[CLS]` token and passes it through a `768 -> 768` linear layer with `tanh` activation.
4. **Classification head:** Dropout (`0.1`) followed by a linear layer (`768 -> 28`) produces 28 raw emotion scores.
5. **Prediction:** Softmax turns those scores into probabilities summing to 1, and the top emotion is returned.

### Where the 109,503,772 parameters live
- Embeddings (word, position, segment, LayerNorm): **23,837,184**
- 12-layer encoder: **85,054,464**
- Pooler (`768 -> 768`): **590,592**
- Classifier head (`768 -> 28`): **21,532**

---

## 3. Training Procedure

- **Loss:** Class-weighted cross-entropy with **label smoothing (`0.05`)** to avoid overconfidence on noisy labels.
- **Handling class imbalance (`balanced_pow_0.25`):** Uses fourth-root inverse-frequency weighting normalized to mean `1.0`.
  - `neutral` = **`0.4502`**, `grief` = **`1.9170`** (**`4.26x`** gap). Other examples: `admiration` = `0.6640`, `relief` = `1.5641`, `pride` = `1.7926`.
- **Fine-tuning setup:** Starts from the pretrained `bert-base-uncased` encoder with a newly initialized 28-class head. All layers are updated together.
  - **Optimizer:** `AdamW` with learning rate **`2e-5`** (`0.00002`) — intentionally small so fine-tuning adapts BERT without erasing pretrained knowledge.
  - **Weight decay:** `0.01`, skipped for parameter names matching `bias` or `LayerNorm.weight`.
  - **LR schedule:** Linearly warms up for the first **`10%`** of steps, then linearly decays to zero.
  - **Batch size:** `32` for training (~1,135 steps/epoch), `64` for validation.
  - **Gradient clipping:** Global norm capped at `1.0`.
  - **Mixed precision:** Runs training and validation with CUDA `autocast` and `GradScaler`; saved checkpoint is `float32`.
- **Epochs & checkpoint selection:** Trained for all **`5` epochs** (no early stopping). The epoch with the highest validation Macro-F1 (**Epoch 2**, `0.5038`) was kept.

| Epoch | Train Loss | Val Macro F1 | Kept |
| ---: | ---: | ---: | :---: |
| 1 | `2.3763` | `0.4487` | |
| 2 | `1.6597` | **`0.5038`** | **Yes** |
| 3 | `1.4373` | `0.4941` | |
| 4 | `1.2711` | `0.5014` | |
| 5 | `1.1611` | `0.4993` | |

- **Runtime & hardware:** Trained on **`GPU (NVIDIA L4)`** in **`700.90 s`** (~11.7 min). CPU inference latency was not benchmarked during the GPU run (the loader supports optional dynamic INT8 CPU quantization).

---

## 4. Test Evaluation Results

Measured on the 4,590 single-label test comments (`artifacts/bert/metrics.json`):

| Metric | Score |
| --- | ---: |
| Accuracy | **`0.6190`** (highest of all 8 models) |
| Macro F1 | `0.5023` |
| Weighted F1 | **`0.6104`** (highest of all 8 models) |
| Top-3 Accuracy | `0.8597` |

- **Best emotions (F1):** `gratitude` (`0.9216`), `amusement` (`0.8317`), `love` (`0.8274`), `fear` (`0.7132`), `admiration` (`0.6977`).
- **Worst emotions (F1):** `grief` (`0.0000`), `relief` (`0.0000`), `realization` (`0.2185`), `pride` (`0.2222`), `annoyance` (`0.2932`).
