# Bidirectional LSTM + Attention

**Model ID:** `bilstm` · **Track:** From scratch (no pretrained weights) · **Parameters:** `3,723,108`

## 1. Design Choices & Why

| Choice | Why |
| --- | --- |
| Single-label GoEmotions (`simplified`, 28 classes) | Keeps the task a clean 28-way classification problem across all 8 models (36,308 train / 4,548 val / 4,590 test). |
| Light text cleanup (keep punctuation, emojis, map URLs/handles to placeholders) | Removes Reddit noise while preserving emotional signals like `!!!`, `???`, and emojis. |
| Train-only word vocabulary (`min_freq=2`, actual `12,421` tokens, `max_length=96`) | Drops one-off typos while avoiding data leakage; 96 tokens covers almost every comment without truncation (0 val/test rows cut, only 2 train rows). |
| 2-layer Bidirectional LSTM (200-dim embeddings, 160 hidden/direction) | Reads text sequentially in both directions to capture word order, negation, and phrasing — while staying small enough to learn directly from 36K comments without pretraining. |
| Masked attention + max pooling (`attn_max`) | Attention learns to focus on emotionally decisive words while max pooling catches strong single-word triggers anywhere in the comment, ignoring empty padding. |
| Dropout (`0.35` / `0.175`) + weight decay (`1e-4`) + gradient clipping | Prevents overfitting in a network trained from scratch and stops exploding gradients across long sequences. |
| Mild class weighting (`balanced_pow_0.25`) + label smoothing (`0.05`) | Lifts rare emotions (`4.26×` ratio) and prevents overconfident predictions on ambiguous or noisy Reddit labels. |
| Plateau-based LR decay + early stopping on val Macro-F1 | Automatically slows learning when progress stalls and restores the best validation checkpoint. |

## 2. How This Type of Model Learns

A Bidirectional LSTM is a **sequential neural representation learner**. Instead of treating a comment as an unordered bag of words, it learns **both** what words mean (embeddings) **and** how meaning builds step by step across a sentence — purely from the labeled emotion data, starting from random numbers.

- **Memory gates:** As it reads one token at a time, internal gates decide what context to remember, what to forget, and what to pass forward. Running a second pass **backward** gives every token access to both earlier and later words.
- **Learning what to pay attention to:** During backpropagation, the error from the emotion label flows backward through the attention layer and across time steps. Tokens that consistently signal an emotion gain stronger embeddings and higher attention weight, while filler words fade into the background.
- Because it starts with no prior knowledge of English, it can only learn words and patterns seen in the 36,308 training comments — which puts it ahead of classical models but behind pretrained Transformers.

## 3. How It Operates

1. The lightly cleaned comment is lowercased, split into tokens (keeping placeholders, contractions, repeated `!`/`?`, and emojis), mapped to the 12,421-word vocabulary, and padded/trimmed to 96 tokens.
2. Each token becomes a learned 200-number meaning vector.
3. Two stacked bidirectional LSTM layers read the sequence forward and backward (ignoring padding), producing a context-aware vector for every real token.
4. Two summaries are built and joined:
   - **Attention summary:** a weighted average focused on the most emotionally relevant tokens.
   - **Max-pooled summary:** the strongest signal per feature anywhere in the comment.
5. A small two-layer classifier maps the combined summary to 28 emotion scores, softmax turns them into probabilities, and the highest emotion wins.

## 4. Training Procedure

- **Data:** Vocabulary built and all weights initialized randomly on the 36,308 training comments.
- **Objective:** `balanced_pow_0.25`-weighted cross-entropy with `0.05` label smoothing.
- **Optimization:** `AdamW` (`lr = 0.001`, `weight_decay = 0.0001`), batch size `64`, gradients clipped to avoid instability. Learning rate is halved whenever validation Macro-F1 stalls for `1` epoch.
- **Stopping & runtime:** Evaluated validation Macro-F1 on 4,548 val rows each epoch; stopped early after `5` epochs without improvement (ran **`21` of `22`** max epochs) and restored the best weights. Total time: **`232.87 s`** (~3.9 min) on GPU.

## 5. Evaluation Results

Tested on the 4,590 single-label test comments (`artifacts/bilstm/metrics.json`):

| Accuracy | Macro F1 | Weighted F1 | Top-3 Acc | CPU Latency |
| ---: | ---: | ---: | ---: | ---: |
| `0.5924` | `0.4740` | `0.5822` | `0.8227` | Not measured (GPU run) |

Strongest from-scratch model (+4.8 Macro-F1 over Linear SVM).

- **Strongest (F1):** `gratitude` (`0.9159`), `love` (`0.8057`), `amusement` (`0.7990`), `remorse` (`0.6792`), `neutral` (`0.6659`).
- **Weakest (F1):** `grief` (`0.0000`, 2 test rows), `relief` (`0.1667`, 7 test rows), `realization` (`0.1912`), `annoyance` (`0.2647`), `disappointment` (`0.2685`).
