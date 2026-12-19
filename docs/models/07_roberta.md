# RoBERTa-base (`roberta-base`)

- **Model ID:** `roberta`
- **Track:** Pretrained Transformer (fine-tuned via HuggingFace + PyTorch)
- **Base checkpoint:** `roberta-base`
- **Parameters:** `124,667,164` (largest model in the project)
- **Seed:** `42`
- **Source files:** [hf_transformer.py](../../src/models/hf_transformer.py), [base.py](../../src/models/base.py), [preprocess.py](../../src/data/preprocess.py), [train_transformer.py](../../scripts/train_transformer.py)
- **Artifacts:** `artifacts/roberta/`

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

### Tokenization (`RobertaTokenizer` / Byte-Level BPE)
- Uses **byte-level BPE** with a much larger **`50,265`-token** vocabulary. Because it works on raw bytes, unusual symbols, slang, and emojis are represented cleanly instead of falling back to `<UNK>`.
- **Preserves capitalization** — this is the **only cased model** in the project, so cues like ALL CAPS ("I AM SO DONE") stay visible to the encoder.
- Wraps each comment as `<s> tokens </s>`, padding or truncating to **`128` tokens** (supports up to `512`).

---

## 2. How the Model Operates

RoBERTa-base uses the same core 12-layer bidirectional Transformer layout as BERT-base (`768` hidden size, `12` attention heads, `3,072` feed-forward width), but was originally pretrained more heavily (more data, longer training, dynamic masking, no Next Sentence Prediction objective) and uses a bigger cased byte-level vocabulary.

### Step-by-step flow
1. **Input embeddings:** Combines token embeddings (`50,265` entries), position embeddings (`514` entries due to padding offset), and a single constant segment embedding type, followed by layer normalization and dropout (`0.1`).
2. **12 Transformer encoder layers:** Each layer applies 12-head bidirectional self-attention and a `768 -> 3,072 -> 768` GELU feed-forward block with residual connections, layer normalization, and `0.1` dropout.
3. **Classification head:**
   - Takes the final `768`-number vector at the leading `<s>` token.
   - Applies dropout (`0.1`), a hidden linear layer (`768 -> 768`), and a `tanh` activation.
   - Applies dropout (`0.1`) and a final linear projection (`768 -> 28`) to output 28 emotion scores.
4. **Prediction:** Softmax converts the scores into probabilities summing to 1, and the highest emotion wins.

### Where the 124,667,164 parameters live
- Embeddings (word, position, segment, LayerNorm): **39,000,576** (bigger than BERT because of the 50,265-token vocabulary)
- 12-layer encoder: **85,054,464**
- Classifier head (`dense` + `out_proj`): **612,124**

---

## 3. Training Procedure

- **Loss:** Class-weighted cross-entropy with **label smoothing (`0.05`)**.
- **Handling class imbalance (`balanced_pow_0.25`):** Fourth-root inverse-frequency weighting normalized to mean `1.0`.
  - `neutral` = **`0.4502`**, `grief` = **`1.9170`** (**`4.26x`** gap). Other examples: `admiration` = `0.6640`, `relief` = `1.5641`, `pride` = `1.7926`.
- **Fine-tuning setup:** Starts from pretrained `roberta-base` with a newly initialized classification head.
  - **Optimizer:** `AdamW` with learning rate **`2e-5`** (`0.00002`).
  - **Weight decay:** `0.01`, skipped for parameter names matching `bias` or `LayerNorm.weight`.
  - **LR schedule:** Linear warmup for the first **`10%`** of steps, then linear decay to zero.
  - **Batch size:** `32` for training (~1,135 steps/epoch), `64` for validation.
  - **Gradient clipping:** Global norm capped at `1.0`.
  - **Mixed precision:** Runs training and validation with CUDA `autocast` and `GradScaler`; saved weights are `float32`.
- **Epochs & checkpoint selection:** Trained for all **`5` epochs** (no early stopping). Validation Macro-F1 peaked on the final epoch (**Epoch 5**, `0.5183`), so that checkpoint was kept.

| Epoch | Train Loss | Val Macro F1 | Kept |
| ---: | ---: | ---: | :---: |
| 1 | `2.2992` | `0.4711` | |
| 2 | `1.6668` | `0.5015` | |
| 3 | `1.4881` | `0.5090` | |
| 4 | `1.3562` | `0.5089` | |
| 5 | `1.2551` | **`0.5183`** | **Yes** |

- **Runtime & hardware:** Trained on **`GPU (NVIDIA L4)`** in **`742.06 s`** (~12.4 min). CPU inference latency was not benchmarked during the GPU run (optional dynamic INT8 CPU quantization is supported at load time).

---

## 4. Test Evaluation Results

Measured on the 4,590 single-label test comments (`artifacts/roberta/metrics.json`):

| Metric | Score |
| --- | ---: |
| Accuracy | `0.5989` |
| Macro F1 | **`0.5317`** (highest of all 8 models) |
| Weighted F1 | `0.6006` |
| Top-3 Accuracy | **`0.8627`** (highest of all 8 models) |

RoBERTa is the **strongest overall model for balanced emotion recognition** — its cased byte-level vocabulary and heavier pretraining help it handle rare and nuanced emotions better than the other models (for example, `fear` F1 = `0.7391` and `admiration` F1 = `0.7152`).

- **Best emotions (F1):** `gratitude` (`0.9231`), `amusement` (`0.8146`), `love` (`0.8069`), `fear` (`0.7391`), `admiration` (`0.7152`).
- **Worst emotions (F1):** `grief` (`0.0000`), `realization` (`0.2293`), `annoyance` (`0.2965`), `disappointment` (`0.3333`), `excitement` (`0.3939`).
