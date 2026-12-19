# DistilBERT-base (`distilbert-base-uncased`)

**Model ID:** `distilbert` · **Track:** Pretrained Transformer (distilled) · **Parameters:** `66,975,004`

## 1. Design Choices & Why

| Choice | Why |
| --- | --- |
| Single-label GoEmotions (`simplified`, 28 classes) | Keeps the task a clean 28-way classification problem across all 8 models (36,308 train / 4,548 val / 4,590 test). |
| Light text cleanup (keep punctuation, emojis, map URLs/handles to placeholders) | Removes Reddit noise while preserving emotional signals like `!!!`, `???`, and emojis. |
| Distilled 6-layer encoder (`distilbert-base-uncased`) | Cuts BERT's depth in half (~39% fewer parameters, nearly 2× faster to train) while keeping most of its language understanding. |
| WordPiece subword tokenizer (`30,522` tokens, lowercased, `max_length = 128`) | Same subword scheme as BERT; handles slang and typos without collapsing them to `<UNK>`. |
| Mild class weighting (`balanced_pow_0.25`) + label smoothing (`0.05`) | Gently lifts rare emotions (`4.26×` ratio) and prevents overconfident predictions on ambiguous Reddit labels. |
| Slightly higher learning rate (`3e-5`) vs. BERT (`2e-5`) | Shallower distilled encoders tolerate slightly larger fine-tuning steps without hurting stability. |
| Best-epoch selection on validation Macro-F1 (over 5 epochs) | Guards against overfitting and picks the checkpoint with the best balance across all 28 emotions. |

## 2. How This Type of Model Learns

DistilBERT relies on **three stages of learning** — adding **knowledge distillation** between pretraining and fine-tuning:

1. **Teacher pretraining (before this project):** A full 12-layer BERT model first learned bidirectional English understanding from huge text corpora.
2. **Distillation (before this project):** A smaller 6-layer student model was trained to **imitate the teacher's full behavior** — matching both its output probability distributions (its "soft" intuitions about which words are plausible) and internal representations — compressing 12 layers of knowledge into 6.
3. **Fine-tuning (this project):** We attach a fresh emotion classifier head and adapt the distilled encoder directly to our 28 labeled emotions using self-attention and gradient updates.

Because it is half as deep, it trains and runs much faster than BERT while preserving almost the same contextual grasp of emotion.

## 3. How It Operates

1. The lightly cleaned comment is lowercased, split into WordPiece subwords, and wrapped with `[CLS]` and `[SEP]`, padded or truncated to 128 tokens.
2. Token and position embeddings (no segment embeddings) flow through 6 bidirectional Transformer layers with 12 attention heads each.
3. The final `[CLS]` summary vector passes through a small ReLU projection layer, dropout (`0.2`), and a linear classifier producing 28 emotion scores.
4. Softmax converts those scores into probabilities summing to 1, and the highest-scoring emotion wins.

## 4. Training Procedure

- **Data:** Fine-tuned end-to-end on the 36,308 training comments with a randomly initialized classification head.
- **Objective:** `balanced_pow_0.25`-weighted cross-entropy with `0.05` label smoothing.
- **Optimization:** `AdamW` (`lr = 3e-5`, light weight decay `0.01`), batch size `32`, linear warmup over the first `10%` of steps followed by linear decay to zero, with gradient clipping for stability.
- **Selection & runtime:** Trained for `5` full epochs and evaluated on the 4,548 validation rows after each epoch. **Epoch 3** achieved the best validation Macro-F1 (**`0.5072`**) and was kept. Total training time: **`388.91 s`** (~6.5 min, **fastest Transformer**) on GPU.

| Epoch | 1 | 2 | 3 (kept) | 4 | 5 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Train Loss | `2.2981` | `1.6463` | `1.4161` | `1.2346` | `1.1098` |
| Val Macro F1 | `0.4560` | `0.4987` | **`0.5072`** | `0.5038` | `0.5064` |

## 5. Evaluation Results

Tested on the 4,590 single-label test comments (`artifacts/distilbert/metrics.json`):

| Accuracy | Macro F1 | Weighted F1 | Top-3 Acc | CPU Latency |
| ---: | ---: | ---: | ---: | ---: |
| `0.6004` | `0.5092` | `0.6001` | `0.8542` | Not measured (GPU run) |

- **Strongest (F1):** `gratitude` (`0.9141`), `love` (`0.8378`), `amusement` (`0.8252`), `fear` (`0.7000`), `admiration` (`0.6953`).
- **Weakest (F1):** `grief` (`0.0000`, 2 test rows), `pride` (`0.2222`, 7 test rows), `realization` (`0.2370`), `disappointment` (`0.3190`), `annoyance` (`0.3198`).
