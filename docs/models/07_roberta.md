# RoBERTa-base (`roberta-base`)

**Model ID:** `roberta` · **Track:** Pretrained Transformer · **Parameters:** `124,667,164` (largest model)

## 1. Design Choices & Why

| Choice | Why |
| --- | --- |
| Single-label GoEmotions (`simplified`, 28 classes) | Keeps the task a clean 28-way classification problem across all 8 models (36,308 train / 4,548 val / 4,590 test). |
| Light text cleanup (keep punctuation, emojis, capitalization, map URLs/handles to placeholders) | Removes Reddit noise while preserving strong emotional signals like `!!!`, ALL CAPS, and emojis. |
| Pretrained `roberta-base` (12 layers, 768 hidden, 12 heads) | Same core depth and width as BERT-base, but pretrained more thoroughly for stronger nuanced language understanding. |
| **Cased** Byte-Level BPE tokenizer (`50,265` tokens, `max_length = 128`) | The **only cased model** here — keeps ALL-CAPS emphasis visible and represents emojis, slang, and punctuation smoothly without falling back to `<UNK>`. |
| Mild class weighting (`balanced_pow_0.25`) + label smoothing (`0.05`) | Gently lifts rare emotions (`4.26×` ratio) and prevents overconfident predictions on ambiguous Reddit labels. |
| Small learning rate (`2e-5`) + warmup then linear decay | Adapts pretrained representations to emotion nuances without overwriting general language knowledge. |
| Best-epoch selection on validation Macro-F1 (over 5 epochs) | Keeps the checkpoint with the strongest balance across rare and frequent emotions. |

## 2. How This Type of Model Learns

Like BERT, RoBERTa uses **two-stage transfer learning with bidirectional self-attention** — first learning general language from unlabeled text, then fine-tuning all layers on our 28 emotions.

What makes RoBERTa's learned representations stronger is **how it was pretrained**:
- Trained on **much more text** for longer, using **dynamic masking** (masking different words every time it saw a sentence, instead of memorizing one static mask).
- Dropped BERT's next-sentence-prediction task to focus entirely on deep contextual word prediction.
- Learned over a **cased byte-level vocabulary**, so tone clues like capitalization and informal internet symbols became part of its native representation.

During fine-tuning here, a fresh emotion head guides those rich representations to separate closely related emotions (like `annoyance` vs. `anger`, or `fear` vs. `nervousness`).

## 3. How It Operates

1. The lightly cleaned comment keeps its original capitalization, is split into byte-level BPE tokens, and is wrapped with `<s>` and `</s>`, padded or truncated to 128 tokens.
2. Embeddings feed into 12 stacked bidirectional Transformer layers (12 attention heads each), allowing every token to attend to the entire comment.
3. The final hidden state of the leading `<s>` token passes through dropout, a `tanh` dense layer, dropout again, and a linear classifier producing 28 emotion scores.
4. Softmax converts those scores into probabilities summing to 1, and the highest-scoring emotion wins.

## 4. Training Procedure

- **Data:** Fine-tuned end-to-end on the 36,308 training comments with a randomly initialized two-layer classification head.
- **Objective:** `balanced_pow_0.25`-weighted cross-entropy with `0.05` label smoothing.
- **Optimization:** `AdamW` (`lr = 2e-5`, light weight decay `0.01`), batch size `32`, linear warmup over the first `10%` of steps followed by linear decay to zero, with gradient clipping for stability.
- **Selection & runtime:** Trained for `5` full epochs and evaluated on the 4,548 validation rows after each epoch. Validation Macro-F1 peaked at **Epoch 5 (`0.5183`)**, which was kept. Total training time: **`742.06 s`** (~12.4 min) on GPU.

| Epoch | 1 | 2 | 3 | 4 | 5 (kept) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Train Loss | `2.2992` | `1.6668` | `1.4881` | `1.3562` | `1.2551` |
| Val Macro F1 | `0.4711` | `0.5015` | `0.5090` | `0.5089` | **`0.5183`** |

## 5. Evaluation Results

Tested on the 4,590 single-label test comments (`artifacts/roberta/metrics.json`):

| Accuracy | Macro F1 | Weighted F1 | Top-3 Acc | CPU Latency |
| ---: | ---: | ---: | ---: | ---: |
| `0.5989` | **`0.5317`** (highest) | `0.6006` | **`0.8627`** (highest) | Not measured (GPU run) |

- **Strongest (F1):** `gratitude` (`0.9231`), `amusement` (`0.8146`), `love` (`0.8069`), `fear` (`0.7391`), `admiration` (`0.7152`).
- **Weakest (F1):** `grief` (`0.0000`, 2 test rows), `realization` (`0.2293`), `annoyance` (`0.2965`), `disappointment` (`0.3333`), `excitement` (`0.3939`).
