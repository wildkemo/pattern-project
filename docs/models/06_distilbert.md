# DistilBERT-base (`distilbert-base-uncased`)

- **Model ID:** `distilbert`
- **Track:** Pretrained Transformer (distilled encoder, fine-tuned via HuggingFace + PyTorch)
- **Base checkpoint:** `distilbert-base-uncased`
- **Parameters:** `66,975,004` (~39% smaller than BERT-base)
- **Seed:** `42`
- **Source files:** [hf_transformer.py](../../src/models/hf_transformer.py), [base.py](../../src/models/base.py), [preprocess.py](../../src/data/preprocess.py), [train_transformer.py](../../scripts/train_transformer.py)
- **Artifacts:** `artifacts/distilbert/`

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
- Uses the exact same WordPiece tokenizer and **`30,522`-token** uncased vocabulary as BERT-base.
- **Lowercases** all text.
- Wraps each comment as `[CLS] tokens [SEP]`, padding or truncating to **`128` tokens** (supports up to `512`).

---

## 2. How the Model Operates

DistilBERT is a compact student model originally trained via **knowledge distillation** to imitate BERT-base's behavior while running roughly twice as fast. Compared to BERT-base, it keeps the same `768` width and `12` attention heads, but **cuts the depth in half (6 layers instead of 12)** and drops segment (`token_type`) embeddings and BERT's `tanh` pooler.

### Step-by-step flow
1. **Input embeddings:** Combines word embeddings and learned position embeddings (`768` dims), followed by layer normalization and dropout (`0.1`). No segment embeddings are used.
2. **6 Transformer encoder layers:** Each layer runs 12-head bidirectional self-attention and a `768 -> 3,072 -> 768` GELU feed-forward block with residual connections, layer normalization, and `0.1` dropout.
3. **Classification head:**
   - Takes the final `768`-number vector at the `[CLS]` token.
   - Passes it through a `pre_classifier` linear layer (`768 -> 768`) with ReLU activation.
   - Applies dropout (`0.2`), then a final linear layer (`768 -> 28`) to output 28 emotion scores.
4. **Prediction:** Softmax converts the scores into probabilities summing to 1, and the highest emotion wins.

### Where the 66,975,004 parameters live
- Embeddings (word, position, LayerNorm): **23,835,648**
- 6-layer encoder: **42,527,232** (exactly half of BERT-base's encoder)
- Classifier head (`pre_classifier` + `classifier`): **612,124**

---

## 3. Training Procedure

- **Loss:** Class-weighted cross-entropy with **label smoothing (`0.05`)**.
- **Handling class imbalance (`balanced_pow_0.25`):** Fourth-root inverse-frequency weighting normalized to mean `1.0`.
  - `neutral` = **`0.4502`**, `grief` = **`1.9170`** (**`4.26x`** gap). Other examples: `admiration` = `0.6640`, `relief` = `1.5641`, `pride` = `1.7926`.
- **Fine-tuning setup:** Starts from pretrained `distilbert-base-uncased` with newly initialized `pre_classifier` and `classifier` layers.
  - **Optimizer:** `AdamW` with learning rate **`3e-5`** (`0.00003`) — slightly higher than BERT/RoBERTa because the shallower network tolerates larger steps.
  - **Weight decay:** `0.01`, skipped for parameter names matching `bias` or `LayerNorm.weight`.
  - **LR schedule:** Linear warmup for the first **`10%`** of steps, then linear decay to zero.
  - **Batch size:** `32` for training (~1,135 steps/epoch), `64` for validation.
  - **Gradient clipping:** Global norm capped at `1.0`.
  - **Mixed precision:** Runs training and validation with CUDA `autocast` and `GradScaler`; saved weights are `float32`.
- **Epochs & checkpoint selection:** Trained for all **`5` epochs** (no early stopping). The best validation Macro-F1 checkpoint (**Epoch 3**, `0.5072`) was kept.

| Epoch | Train Loss | Val Macro F1 | Kept |
| ---: | ---: | ---: | :---: |
| 1 | `2.2981` | `0.4560` | |
| 2 | `1.6463` | `0.4987` | |
| 3 | `1.4161` | **`0.5072`** | **Yes** |
| 4 | `1.2346` | `0.5038` | |
| 5 | `1.1098` | `0.5064` | |

- **Runtime & hardware:** Trained on **`GPU (NVIDIA L4)`** in **`388.91 s`** (~6.5 min — **fastest Transformer** to train). CPU inference latency was not benchmarked during the GPU run (optional dynamic INT8 CPU quantization is supported at load time).

---

## 4. Test Evaluation Results

Measured on the 4,590 single-label test comments (`artifacts/distilbert/metrics.json`):

| Metric | Score |
| --- | ---: |
| Accuracy | `0.6004` |
| Macro F1 | `0.5092` |
| Weighted F1 | `0.6001` |
| Top-3 Accuracy | `0.8542` |

Despite having half as many encoder layers as BERT-base, DistilBERT actually beat BERT on test Macro-F1 (`0.5092` vs. `0.5023`) while training in nearly half the time.

- **Best emotions (F1):** `gratitude` (`0.9141`), `love` (`0.8378`), `amusement` (`0.8252`), `fear` (`0.7000`), `admiration` (`0.6953`).
- **Worst emotions (F1):** `grief` (`0.0000`), `pride` (`0.2222`), `realization` (`0.2370`), `disappointment` (`0.3190`), `annoyance` (`0.3198`).
