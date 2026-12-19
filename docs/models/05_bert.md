# BERT-base (`bert-base-uncased`)

**Model ID:** `bert` · **Track:** Pretrained Transformer · **Parameters:** `109,503,772`

## 1. Design Choices & Why

| Choice | Why |
| --- | --- |
| Single-label GoEmotions (`simplified`, 28 classes) | Keeps the task a clean 28-way classification problem across all 8 models (36,308 train / 4,548 val / 4,590 test). |
| Light text cleanup (keep punctuation, emojis, map URLs/handles to placeholders) | Removes Reddit noise while preserving emotional signals like `!!!`, `???`, and emojis. |
| Pretrained `bert-base-uncased` (12 layers, 768 hidden, 12 heads) | Provides a strong bidirectional English baseline already trained on vast text, so we adapt existing understanding instead of learning language from scratch. |
| WordPiece subword tokenizer (`30,522` tokens, lowercased, `max_length = 128`) | Breaks rare or misspelled words into known subwords instead of losing them to `<UNK>`, while keeping sequences compact. |
| Mild class weighting (`balanced_pow_0.25`) + label smoothing (`0.05`) | Gently lifts rare emotions (`4.26×` ratio) and prevents overconfident predictions on ambiguous Reddit labels. |
| Very small learning rate (`2e-5`) + warmup then linear decay | Adapts the pretrained encoder smoothly to emotions without erasing its general language knowledge. |
| Best-epoch selection on validation Macro-F1 (over 5 epochs) | Guards against late-epoch overfitting and picks the checkpoint with the best balance across all 28 emotions. |

## 2. How This Type of Model Learns

BERT learns through **two-stage transfer learning** using **bidirectional self-attention**:

1. **Pretraining (before this project):** On massive unlabeled text, BERT learned grammar, word meaning, and context by filling in masked words using clues from *both* left and right sides of a sentence (plus judging sentence relationships).
2. **Fine-tuning (this project):** We attach a fresh 28-class head and gently nudge the entire network on our labeled emotion comments. Early layers keep general linguistic patterns, while upper layers and the head specialize in subtle emotional cues (sarcasm, tone, negation, implied praise or frustration).

Unlike an LSTM that reads words one step at a time, **every word directly connects to every other word in every layer** via self-attention — making it much better at grasping long-range context and nuance.

## 3. How It Operates

1. The lightly cleaned comment is lowercased, broken into WordPiece subwords, and wrapped with `[CLS]` (summary marker) and `[SEP]` (end marker), padded or truncated to 128 tokens.
2. Token, position, and segment embeddings feed into 12 stacked Transformer layers, where 12 attention heads let every token weigh context from the entire comment at once.
3. The final representation of the `[CLS]` token acts as the comment's overall summary, passing through a small `tanh` pooling layer, dropout (`0.1`), and a linear classifier producing 28 emotion scores.
4. Softmax converts those scores into probabilities summing to 1, and the highest-scoring emotion wins.

## 4. Training Procedure

- **Data:** Fine-tuned end-to-end on the 36,308 training comments with a randomly initialized 28-class head.
- **Objective:** `balanced_pow_0.25`-weighted cross-entropy with `0.05` label smoothing.
- **Optimization:** `AdamW` (`lr = 2e-5`, light weight decay `0.01`), batch size `32`, linear warmup over the first `10%` of steps followed by linear decay to zero, with gradient clipping for stability.
- **Selection & runtime:** Trained for `5` full epochs and evaluated on the 4,548 validation rows after each epoch. **Epoch 2** achieved the best validation Macro-F1 (**`0.5038`**) and was kept. Total training time: **`700.90 s`** (~11.7 min) on GPU.

| Epoch | 1 | 2 (kept) | 3 | 4 | 5 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Train Loss | `2.3763` | `1.6597` | `1.4373` | `1.2711` | `1.1611` |
| Val Macro F1 | `0.4487` | **`0.5038`** | `0.4941` | `0.5014` | `0.4993` |

## 5. Evaluation Results

Tested on the 4,590 single-label test comments (`artifacts/bert/metrics.json`):

| Accuracy | Macro F1 | Weighted F1 | Top-3 Acc | CPU Latency |
| ---: | ---: | ---: | ---: | ---: |
| **`0.6190`** (highest) | `0.5023` | **`0.6104`** (highest) | `0.8597` | Not measured (GPU run) |

- **Strongest (F1):** `gratitude` (`0.9216`), `amusement` (`0.8317`), `love` (`0.8274`), `fear` (`0.7132`), `admiration` (`0.6977`).
- **Weakest (F1):** `grief` (`0.0000`, 2 test rows), `relief` (`0.0000`, 7 test rows), `realization` (`0.2185`), `pride` (`0.2222`, 7 test rows), `annoyance` (`0.2932`).
