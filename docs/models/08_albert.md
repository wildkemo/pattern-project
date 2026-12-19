# ALBERT-base-v2 (`albert-base-v2`)

- **Model ID:** `albert`
- **Track:** Pretrained Transformer (compact weight-sharing encoder, fine-tuned via HuggingFace + PyTorch)
- **Base checkpoint:** `albert-base-v2`
- **Parameters:** `11,705,116` (smallest Transformer — **~9.4× smaller** than BERT-base)
- **Seed:** `42`
- **Source files:** [hf_transformer.py](../../src/models/hf_transformer.py), [base.py](../../src/models/base.py), [preprocess.py](../../src/data/preprocess.py), [train_transformer.py](../../scripts/train_transformer.py)
- **Artifacts:** `artifacts/albert/`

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

### Tokenization (`AlbertTokenizer` / SentencePiece Unigram)
- Uses **SentencePiece Unigram** subwords with a **`30,000`-token** vocabulary.
- Normalizes quotes, strips accents, and **lowercases** all text (uncased model).
- Wraps each comment as `[CLS] tokens [SEP]`, padding or truncating to **`128` tokens** (supports up to `512`).

---

## 2. How the Model Operates

ALBERT is designed to pack BERT-like capacity into a tiny memory footprint using **two clever shortcuts**:

1. **Smaller embeddings with a projection:** Instead of storing huge `768`-number vectors for every word in the vocabulary, ALBERT stores much smaller `128`-number vectors (`word`, `position`, and `segment` embeddings) and uses one small linear layer (`128 -> 768`) to expand them before entering the encoder.
2. **One shared Transformer layer reused 12 times:** Instead of 12 separate Transformer blocks with 12 separate sets of weights, ALBERT only stores **one** block and loops the data through it **12 times in a row**. This drastically cuts parameter count, though the computer still has to run all 12 passes — which is why ALBERT takes *less* disk/memory space than BERT but *more* wall-clock time to train than DistilBERT.

### Step-by-step flow
1. **Factorized embeddings:** Look up `128`-dim word, position, and segment embeddings, apply layer normalization, then project from `128` up to `768`.
2. **Shared Transformer block × 12:** Runs the exact same 12-head self-attention + `768 -> 3,072 -> 768` (`gelu_new`) feed-forward block 12 times sequentially. The saved config uses `0` hidden and attention dropout.
3. **Summary vector & classifier:** Takes the `[CLS]` token's final `768`-number output, passes it through a `768 -> 768` `tanh` pooler, and then a final linear layer (`768 -> 28`) for the 28 emotion scores.
4. **Prediction:** Softmax converts the scores into probabilities summing to 1, and the highest emotion wins.

### Where the 11,705,116 parameters live
- Factorized embeddings (`128`-dim): **3,906,048**
- Projection (`128 -> 768`): **99,072**
- Single shared Transformer layer (reused 12×): **7,087,872**
- Pooler (`768 -> 768`): **590,592**
- Classifier head (`768 -> 28`): **21,532**

---

## 3. Training Procedure

- **Loss:** Class-weighted cross-entropy with **label smoothing (`0.05`)**.
- **Handling class imbalance (`balanced_pow_0.25`):** Fourth-root inverse-frequency weighting normalized to mean `1.0`.
  - `neutral` = **`0.4502`**, `grief` = **`1.9170`** (**`4.26x`** gap). Other examples: `admiration` = `0.6640`, `relief` = `1.5641`, `pride` = `1.7926`.
- **Fine-tuning setup:** Starts from pretrained `albert-base-v2` with a newly initialized 28-class head.
  - **Optimizer:** `AdamW` with learning rate **`3e-5`** (`0.00003`).
  - **Weight decay:** `0.01`, skipped for parameter names matching `bias` or `LayerNorm.weight`.
  - **LR schedule:** Linear warmup for the first **`10%`** of steps, then linear decay to zero.
  - **Batch size:** `32` for training (~1,135 steps/epoch), `64` for validation.
  - **Gradient clipping:** Global norm capped at `1.0`.
  - **Mixed precision:** Runs training and validation with CUDA `autocast` and `GradScaler`; saved weights are `float32`.
- **Epochs & checkpoint selection:** Trained for all **`5` epochs** (no early stopping). Validation Macro-F1 improved every epoch and peaked at **Epoch 5** (`0.5224`), which was kept.

| Epoch | Train Loss | Val Macro F1 | Kept |
| ---: | ---: | ---: | :---: |
| 1 | `2.3425` | `0.4353` | |
| 2 | `1.7570` | `0.5017` | |
| 3 | `1.5502` | `0.5119` | |
| 4 | `1.3456` | `0.5219` | |
| 5 | `1.1537` | **`0.5224`** | **Yes** |

- **Runtime & hardware:** Trained on **`GPU (NVIDIA L4)`** in **`1,064.08 s`** (~17.7 min — **slowest of the 8 models** because parameter sharing shrinks memory, not the 12 sequential passes needed per batch). CPU inference latency was not benchmarked during the GPU run (optional dynamic INT8 CPU quantization is supported at load time).

---

## 4. Test Evaluation Results

Measured on the 4,590 single-label test comments (`artifacts/albert/metrics.json`):

| Metric | Score |
| --- | ---: |
| Accuracy | `0.6135` |
| Macro F1 | `0.5183` |
| Weighted F1 | `0.6096` |
| Top-3 Accuracy | `0.8556` |

ALBERT delivers the **best accuracy-per-parameter efficiency** among the Transformers: only 11.7M parameters (~3.1× the custom Bi-LSTM) yet 2nd-highest Macro-F1 (`0.5183`, behind RoBERTa's `0.5317`).

- **Best emotions (F1):** `gratitude` (`0.9219`), `love` (`0.8168`), `amusement` (`0.8061`), `remorse` (`0.7048`), `admiration` (`0.7001`).
- **Worst emotions (F1):** `grief` (`0.0000`), `realization` (`0.2313`), `relief` (`0.2500`), `annoyance` (`0.3132`), `disappointment` (`0.3247`).
