# RoBERTa-base (`roberta-base`)

**Model ID:** `roberta` · **Track:** Pretrained Transformer · **Parameters:** `124,667,164` (largest model) · **Source:** [hf_transformer.py](../../src/models/hf_transformer.py), [train_transformer.py](../../scripts/train_transformer.py)

## 1. Design Choices & Why

| Choice | Why |
| --- | --- |
| Single-label GoEmotions (`simplified`, 28 classes) | Keeps the task a clean 28-way classification problem across all 8 models (36,308 train / 4,548 val / 4,590 test after dropping multi-label rows). |
| Light text normalization (clean HTML/control chars, map URLs and Reddit handles to `<URL>`/`<USER>`/`<SUBREDDIT>`, keep punctuation & emojis) | Strips Reddit noise while keeping emotional signals like `!!!`, `???`, capitalization, and emojis. |
| Pretrained `roberta-base` (12 layers, 768 hidden, 12 heads, single segment type) | Same size class as BERT-base, but pretrained more heavily (more data, dynamic masking, no NSP task), giving stronger nuanced language understanding. |
| **Cased** Byte-Level BPE tokenizer (`50,265` tokens, `max_length = 128`) | The **only cased model** in the project — preserves ALL-CAPS emphasis and handles emojis/punctuation cleanly at the byte level instead of turning them into `<UNK>`. |
| `balanced_pow_0.25` class weights + label smoothing (`0.05`) | Gently boosts rare emotions (`4.26×` weight ratio between `grief` and `neutral`) and reduces overconfidence on noisy labels. |
| Low learning rate (`2e-5`) + `AdamW` + `10%` linear warmup/decay | Updates pretrained weights carefully; weight decay (`0.01`) skips `bias` and `LayerNorm.weight`. |
| Mixed precision (CUDA AMP) + gradient clipping (`1.0`) | Cuts GPU memory and speeds up fine-tuning while keeping updates stable. |
| Best-epoch selection by validation Macro-F1 (over 5 epochs) | Keeps the checkpoint with the strongest balance across all 28 emotions. |

## 2. How It Operates

1. The lightly cleaned comment keeps its original capitalization and is split into byte-level BPE tokens wrapped as `<s> tokens </s>`, padded or truncated to 128 tokens.
2. Token, position (514 entries due to padding offset), and single-type segment embeddings (768 dims) feed through 12 bidirectional Transformer encoder layers (12 attention heads each).
3. The final hidden state of `<s>` passes through dropout (`0.1`), a `768 -> 768` `tanh` dense layer, dropout (`0.1`), and a `768 -> 28` output layer to produce 28 emotion scores.
4. Softmax turns those scores into probabilities summing to 1, and the highest-scoring emotion is returned.

## 3. Training Procedure

- **Data:** Fine-tuned end-to-end on the 36,308 training comments (`seed = 42`, shuffled every epoch) with a newly initialized two-layer classification head.
- **Objective:** `balanced_pow_0.25`-weighted cross-entropy with `0.05` label smoothing.
- **Optimizer & schedule:** `AdamW` (`lr = 2e-5`, `weight_decay = 0.01` except `bias`/`LayerNorm.weight`), `batch_size = 32` train / `64` val (~1,135 steps/epoch), linear warmup for `10%` of total steps then linear decay to 0, gradient norm clipped at `1.0`, CUDA mixed precision (saved as `float32`).
- **Selection:** Trained for all **`5` epochs** (no early stopping). Best validation Macro-F1 was **Epoch 5 (`0.5183`)**, which was saved.

| Epoch | 1 | 2 | 3 | 4 | 5 (kept) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Train Loss | `2.2992` | `1.6668` | `1.4881` | `1.3562` | `1.2551` |
| Val Macro F1 | `0.4711` | `0.5015` | `0.5090` | `0.5089` | **`0.5183`** |

- **Runtime:** **`742.06 s`** (~12.4 min) on **`GPU (NVIDIA L4)`**.

## 4. Evaluation Results

Tested on the 4,590 single-label test comments (`artifacts/roberta/metrics.json`):

| Accuracy | Macro F1 | Weighted F1 | Top-3 Acc | CPU Latency |
| ---: | ---: | ---: | ---: | ---: |
| `0.5989` | **`0.5317`** (highest) | `0.6006` | **`0.8627`** (highest) | Not measured (GPU run) |

- **Strongest (F1):** `gratitude` (`0.9231`), `amusement` (`0.8146`), `love` (`0.8069`), `fear` (`0.7391`), `admiration` (`0.7152`).
- **Weakest (F1):** `grief` (`0.0000`, 2 test rows), `realization` (`0.2293`), `annoyance` (`0.2965`), `disappointment` (`0.3333`), `excitement` (`0.3939`).
