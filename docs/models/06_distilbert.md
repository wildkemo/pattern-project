# DistilBERT-base (`distilbert-base-uncased`)

**Model ID:** `distilbert` · **Track:** Pretrained Transformer (distilled) · **Parameters:** `66,975,004` · **Source:** [hf_transformer.py](../../src/models/hf_transformer.py), [train_transformer.py](../../scripts/train_transformer.py)

## 1. Design Choices & Why

| Choice | Why |
| --- | --- |
| Single-label GoEmotions (`simplified`, 28 classes) | Keeps the task a clean 28-way classification problem across all 8 models (36,308 train / 4,548 val / 4,590 test after dropping multi-label rows). |
| Light text normalization (clean HTML/control chars, map URLs and Reddit handles to `<URL>`/`<USER>`/`<SUBREDDIT>`, keep punctuation & emojis) | Strips Reddit noise while keeping emotional signals like `!!!`, `???`, and emojis. |
| Pretrained `distilbert-base-uncased` (6 layers, 768 hidden, 12 heads — no segment embeddings, no pooler) | Distilled from BERT-base to keep most of its accuracy while cutting encoder layers in half (~39% fewer parameters and nearly 2× faster training). |
| WordPiece subword tokenizer (`30,522` tokens, lowercased, `max_length = 128`) | Same tokenizer as BERT-base; handles slang/typos via subwords while keeping sequences short and fast. |
| Slightly higher learning rate (`3e-5`) vs. BERT (`2e-5`) | Shallower 6-layer distilled networks can safely take larger fine-tuning steps without hurting stability. |
| `balanced_pow_0.25` class weights + label smoothing (`0.05`) | Gently boosts rare emotions (`4.26×` weight ratio between `grief` and `neutral`) and softens overconfidence on noisy labels. |
| `AdamW` + `10%` linear warmup/decay + AMP + grad clip (`1.0`) | Standard stable fine-tuning recipe with faster GPU training; weight decay (`0.01`) skips `bias` and `LayerNorm.weight`. |
| Best-epoch selection by validation Macro-F1 (over 5 epochs) | Avoids overfitting and selects the checkpoint with the best rare-vs-frequent class balance. |

## 2. How It Operates

1. The lightly cleaned comment is lowercased and split into WordPiece subwords wrapped as `[CLS] tokens [SEP]`, padded or truncated to 128 tokens.
2. Token and position embeddings (768 dims, no segment embeddings) feed through 6 bidirectional Transformer encoder layers (12 attention heads each).
3. The final `[CLS]` vector passes through a `pre_classifier` (`768 -> 768`, ReLU), dropout (`0.2`), and a `768 -> 28` linear layer to produce 28 emotion scores.
4. Softmax turns those scores into probabilities summing to 1, and the highest-scoring emotion is returned.

## 3. Training Procedure

- **Data:** Fine-tuned end-to-end on the 36,308 training comments (`seed = 42`, shuffled every epoch) with newly initialized `pre_classifier` and `classifier` layers.
- **Objective:** `balanced_pow_0.25`-weighted cross-entropy with `0.05` label smoothing.
- **Optimizer & schedule:** `AdamW` (`lr = 3e-5`, `weight_decay = 0.01` except `bias`/`LayerNorm.weight`), `batch_size = 32` train / `64` val (~1,135 steps/epoch), linear warmup for `10%` of total steps then linear decay to 0, gradient norm clipped at `1.0`, CUDA mixed precision (saved as `float32`).
- **Selection:** Trained for all **`5` epochs** (no early stopping). Best validation Macro-F1 was **Epoch 3 (`0.5072`)**, which was saved.

| Epoch | 1 | 2 | 3 (kept) | 4 | 5 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Train Loss | `2.2981` | `1.6463` | `1.4161` | `1.2346` | `1.1098` |
| Val Macro F1 | `0.4560` | `0.4987` | **`0.5072`** | `0.5038` | `0.5064` |

- **Runtime:** **`388.91 s`** (~6.5 min, **fastest Transformer**) on **`GPU (NVIDIA L4)`**.

## 4. Evaluation Results

Tested on the 4,590 single-label test comments (`artifacts/distilbert/metrics.json`):

| Accuracy | Macro F1 | Weighted F1 | Top-3 Acc | CPU Latency |
| ---: | ---: | ---: | ---: | ---: |
| `0.6004` | `0.5092` | `0.6001` | `0.8542` | Not measured (GPU run) |

- **Strongest (F1):** `gratitude` (`0.9141`), `love` (`0.8378`), `amusement` (`0.8252`), `fear` (`0.7000`), `admiration` (`0.6953`).
- **Weakest (F1):** `grief` (`0.0000`, 2 test rows), `pride` (`0.2222`, 7 test rows), `realization` (`0.2370`), `disappointment` (`0.3190`), `annoyance` (`0.3198`).
