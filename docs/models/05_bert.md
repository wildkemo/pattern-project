# BERT-base (`bert-base-uncased`)

**Model ID:** `bert` · **Track:** Pretrained Transformer · **Parameters:** `109,503,772` · **Source:** [hf_transformer.py](../../src/models/hf_transformer.py), [train_transformer.py](../../scripts/train_transformer.py)

## 1. Design Choices & Why

| Choice | Why |
| --- | --- |
| Single-label GoEmotions (`simplified`, 28 classes) | Keeps the task a clean 28-way classification problem across all 8 models (36,308 train / 4,548 val / 4,590 test after dropping multi-label rows). |
| Light text normalization (clean HTML/control chars, map URLs and Reddit handles to `<URL>`/`<USER>`/`<SUBREDDIT>`, keep punctuation & emojis) | Strips Reddit noise while keeping emotional signals like `!!!`, `???`, and emojis. |
| Pretrained `bert-base-uncased` (12 layers, 768 hidden, 12 heads) | Gives a strong general-purpose English baseline already pretrained on bidirectional context, so fine-tuning adapts existing language understanding instead of learning it from scratch. |
| WordPiece subword tokenizer (`30,522` tokens, lowercased, `max_length = 128`) | Breaks rare or misspelled words into known subwords instead of losing them to `<UNK>`, while keeping sequences short enough for fast training. |
| `balanced_pow_0.25` class weights + label smoothing (`0.05`) | Gently boosts rare emotions (`4.26×` weight ratio between `grief` and `neutral`) and softens overconfidence on noisy single-label Reddit annotations. |
| Low learning rate (`2e-5`) + `AdamW` + `10%` linear warmup/decay | Standard Transformer fine-tuning setup: updates weights gently so pretrained knowledge isn't overwritten, with weight decay (`0.01`) excluded from `bias` and `LayerNorm.weight`. |
| Mixed precision (CUDA AMP) + gradient clipping (`1.0`) | Cuts GPU memory and speeds up training while keeping updates stable. |
| Best-epoch selection by validation Macro-F1 (over 5 epochs) | Guards against later-epoch overfitting and picks the checkpoint with the best balance across rare and frequent emotions. |

## 2. How It Operates

1. The lightly cleaned comment is lowercased and split into WordPiece subwords wrapped as `[CLS] tokens [SEP]`, padded or truncated to 128 tokens.
2. Token, position, and single-segment embeddings (768 dims) feed through 12 Transformer encoder layers, where 12-head self-attention lets every token weigh every other token in both directions.
3. The final hidden state of `[CLS]` goes through BERT's `768 -> 768` `tanh` pooler, dropout (`0.1`), and a `768 -> 28` linear head to produce 28 emotion scores.
4. Softmax turns those scores into probabilities summing to 1, and the highest-scoring emotion is returned.

## 3. Training Procedure

- **Data:** Fine-tuned end-to-end on the 36,308 training comments (`seed = 42`, shuffled every epoch) with a newly initialized 28-class head.
- **Objective:** `balanced_pow_0.25`-weighted cross-entropy with `0.05` label smoothing.
- **Optimizer & schedule:** `AdamW` (`lr = 2e-5`, `weight_decay = 0.01` except `bias`/`LayerNorm.weight`), `batch_size = 32` train / `64` val (~1,135 steps/epoch), linear warmup for `10%` of total steps then linear decay to 0, gradient norm clipped at `1.0`, CUDA mixed precision (saved as `float32`).
- **Selection:** Trained for all **`5` epochs** (no early stopping). Best validation Macro-F1 was **Epoch 2 (`0.5038`)**, which was saved.

| Epoch | 1 | 2 (kept) | 3 | 4 | 5 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Train Loss | `2.3763` | `1.6597` | `1.4373` | `1.2711` | `1.1611` |
| Val Macro F1 | `0.4487` | **`0.5038`** | `0.4941` | `0.5014` | `0.4993` |

- **Runtime:** **`700.90 s`** (~11.7 min) on **`GPU (NVIDIA L4)`**.

## 4. Evaluation Results

Tested on the 4,590 single-label test comments (`artifacts/bert/metrics.json`):

| Accuracy | Macro F1 | Weighted F1 | Top-3 Acc | CPU Latency |
| ---: | ---: | ---: | ---: | ---: |
| **`0.6190`** (highest) | `0.5023` | **`0.6104`** (highest) | `0.8597` | Not measured (GPU run) |

- **Strongest (F1):** `gratitude` (`0.9216`), `amusement` (`0.8317`), `love` (`0.8274`), `fear` (`0.7132`), `admiration` (`0.6977`).
- **Weakest (F1):** `grief` (`0.0000`, 2 test rows), `relief` (`0.0000`, 7 test rows), `realization` (`0.2185`), `pride` (`0.2222`, 7 test rows), `annoyance` (`0.2932`).
