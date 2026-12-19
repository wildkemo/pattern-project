# Bidirectional LSTM + Attention (Custom)

**Model ID:** `bilstm` · **Track:** From scratch (PyTorch, random init) · **Parameters:** `3,723,108` · **Source:** [custom_bilstm.py](../../src/models/custom_bilstm.py), [train_bilstm.py](../../scripts/train_bilstm.py)

## 1. Design Choices & Why

| Choice | Why |
| --- | --- |
| Single-label GoEmotions (`simplified`, 28 classes) | Keeps the task a clean 28-way classification problem across all 8 models (36,308 train / 4,548 val / 4,590 test after dropping multi-label rows). |
| Light text normalization (clean HTML/control chars, map URLs and Reddit handles to `<URL>`/`<USER>`/`<SUBREDDIT>`, keep punctuation & emojis) | Cleans platform noise while keeping emotional signals like `!!!`, `???`, and emojis. |
| Train-only word vocabulary (`min_freq=2`, cap `25,000`, actual **`12,421`** tokens, lowercased) + `max_length=96` | Avoids data leakage and removes one-off typos via `<UNK>`. Length 96 covers nearly every comment (val/test have 0 truncations; train truncates only 2 rows). |
| 2-layer Bidirectional LSTM (200-dim embeddings, 160 hidden units/direction) | Reads comments in order both forward and backward, capturing negation and phrasing that bag-of-words models miss — while staying small enough to train from scratch without pretraining. |
| Sequence packing + masked pooling | Skips `<PAD>` tokens so empty padding doesn't pollute hidden states or attention scores. |
| Combined attention + max pooling (`attn_max`) | Attention focuses on the most emotionally relevant words as a weighted summary, while max pooling catches sharp keyword triggers anywhere in the sentence. |
| Dropout (`0.35` / `0.175`) + weight decay (`1e-4`) + gradient clipping (`1.0`) | Controls overfitting on a randomly initialized network and prevents exploding RNN gradients. |
| `balanced_pow_0.25` class weights + label smoothing (`0.05`) | Lifts rare emotions (`4.26×` weight ratio between `grief` and `neutral`) without overreacting to noisy Reddit labels. |
| `AdamW` + `ReduceLROnPlateau` + early stopping on val Macro-F1 | Automatically shrinks learning rate when progress stalls and restores the best validation checkpoint. |

## 2. How It Operates

1. Each comment is lightly cleaned, lowercased, split into tokens (keeping `<URL>`/`<USER>`/`<SUBREDDIT>`, contractions, repeated `!`/`?`, and emojis), mapped to IDs in the 12,421-token vocabulary, and padded/trimmed to 96 tokens.
2. Each token becomes a learned 200-number embedding (2.48M of the 3.72M parameters).
3. Two stacked bidirectional LSTM layers process the real (non-pad) tokens left-to-right and right-to-left, producing a 320-number context vector per token.
4. Two pooling branches summarize the whole comment while ignoring padding:
   - **Attention pooling** (320 values): weighted average focusing on emotionally important tokens.
   - **Max pooling** (320 values): strongest signal per feature across the comment.
5. The concatenated 640-value summary passes through dropout, a `640 -> 160` ReLU layer, lighter dropout, and a `160 -> 28` output layer. Softmax turns the 28 scores into probabilities, and the top emotion wins.

## 3. Training Procedure

- **Data:** Vocabulary fit and weights initialized randomly on the 36,308 training comments (`seed = 42`).
- **Objective:** `balanced_pow_0.25`-weighted cross-entropy with `0.05` label smoothing.
- **Optimizer & schedule:** `AdamW` (`lr = 0.001`, `weight_decay = 0.0001`), `batch_size = 64` (train, shuffled) / `128` (val), gradient norm clipped at `1.0`. `ReduceLROnPlateau` halves the LR whenever validation Macro-F1 fails to improve for `1` epoch.
- **Stopping & selection:** Stopped early on validation Macro-F1 (`patience = 5`, min delta `0.0001`), restoring the best weights. Ran **`21` of `22`** max epochs.
- **Runtime:** **`232.87 s`** (~3.9 min) on **`GPU (NVIDIA L4)`**.

## 4. Evaluation Results

Tested on the 4,590 single-label test comments (`artifacts/bilstm/metrics.json`):

| Accuracy | Macro F1 | Weighted F1 | Top-3 Acc | CPU Latency |
| ---: | ---: | ---: | ---: | ---: |
| `0.5924` | `0.4740` | `0.5822` | `0.8227` | Not measured (GPU run) |

Strongest from-scratch model (+4.8 Macro-F1 over Linear SVM).

- **Strongest (F1):** `gratitude` (`0.9159`), `love` (`0.8057`), `amusement` (`0.7990`), `remorse` (`0.6792`), `neutral` (`0.6659`).
- **Weakest (F1):** `grief` (`0.0000`, 2 test rows), `relief` (`0.1667`, 7 test rows), `realization` (`0.1912`), `annoyance` (`0.2647`), `disappointment` (`0.2685`).
