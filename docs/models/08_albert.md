# ALBERT-base-v2 (`albert-base-v2`)

**Model ID:** `albert` · **Track:** Pretrained Transformer (compact) · **Parameters:** `11,705,116` (smallest Transformer)

## 1. Design Choices & Why

| Choice | Why |
| --- | --- |
| Single-label GoEmotions (`simplified`, 28 classes) | Keeps the task a clean 28-way classification problem across all 8 models (36,308 train / 4,548 val / 4,590 test). |
| Light text cleanup (keep punctuation, emojis, map URLs/handles to placeholders) | Removes Reddit noise while preserving emotional signals like `!!!`, `???`, and emojis. |
| Factorized embeddings (`128`-dim projected up to `768`) | Decouples vocabulary size from encoder width, cutting embedding memory dramatically compared to BERT-base. |
| Cross-layer parameter sharing (1 Transformer layer reused 12×) | Shrinks total model size to **`11.7M` parameters** (~9.4× smaller than BERT-base) while keeping 12 passes of contextual depth. |
| SentencePiece Unigram tokenizer (`30,000` tokens, lowercased, `max_length = 128`) | ALBERT's native subword tokenizer; normalizes quotes/accents and handles unfamiliar words as subword pieces. |
| Mild class weighting (`balanced_pow_0.25`) + label smoothing (`0.05`) | Gently lifts rare emotions (`4.26×` ratio) and prevents overconfident predictions on ambiguous Reddit labels. |
| Slightly higher learning rate (`3e-5`) vs. BERT (`2e-5`) | Suits ALBERT's shared-layer updates over a short 5-epoch fine-tuning run. |
| Best-epoch selection on validation Macro-F1 (over 5 epochs) | Guards against overfitting and picks the checkpoint with the strongest balance across all 28 emotions. |

## 2. How This Type of Model Learns

ALBERT uses the same **two-stage transfer learning** idea as BERT (pretrain on masked language modeling + sentence order prediction, then fine-tune on emotion labels), but learns under a **strict parameter-reuse constraint**:

- Instead of dedicating separate weights to each depth level, a **single shared Transformer layer** must learn transformations that stay useful across all **12 repeated passes** — acting like a natural regularizer that prevents layers from memorizing redundant patterns.
- Because the same weights receive feedback from all 12 depths on every training comment, the model packs strong semantic generalization into very few parameters.
- The trade-off is speed: sharing weights saves **memory**, not **computation** — the model still performs 12 sequential passes for every comment, which makes training slower than DistilBERT or BERT.

## 3. How It Operates

1. The lightly cleaned comment is lowercased (with quotes normalized and accents stripped), broken into SentencePiece subwords, and wrapped with `[CLS]` and `[SEP]`, padded or truncated to 128 tokens.
2. Compact 128-number embeddings are projected up to 768 dimensions to enter the encoder.
3. The sequence passes **12 times in a row** through the **exact same** Transformer layer (12-head bidirectional self-attention and feed-forward block).
4. The final `[CLS]` summary vector goes through a `tanh` pooling layer and a linear classifier producing 28 emotion scores.
5. Softmax converts those scores into probabilities summing to 1, and the highest-scoring emotion wins.

## 4. Training Procedure

- **Data:** Fine-tuned end-to-end on the 36,308 training comments with a randomly initialized 28-class head.
- **Objective:** `balanced_pow_0.25`-weighted cross-entropy with `0.05` label smoothing.
- **Optimization:** `AdamW` (`lr = 3e-5`, light weight decay `0.01`), batch size `32`, linear warmup over the first `10%` of steps followed by linear decay to zero, with gradient clipping for stability.
- **Selection & runtime:** Trained for `5` full epochs and evaluated on the 4,548 validation rows after each epoch. Validation Macro-F1 improved every epoch and peaked at **Epoch 5 (`0.5224`)**, which was kept. Total training time: **`1,064.08 s`** (~17.7 min, **slowest overall**) on GPU.

| Epoch | 1 | 2 | 3 | 4 | 5 (kept) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Train Loss | `2.3425` | `1.7570` | `1.5502` | `1.3456` | `1.1537` |
| Val Macro F1 | `0.4353` | `0.5017` | `0.5119` | `0.5219` | **`0.5224`** |

## 5. Evaluation Results

Tested on the 4,590 single-label test comments (`artifacts/albert/metrics.json`):

| Accuracy | Macro F1 | Weighted F1 | Top-3 Acc | CPU Latency |
| ---: | ---: | ---: | ---: | ---: |
| `0.6135` | `0.5183` | `0.6096` | `0.8556` | Not measured (GPU run) |

Best efficiency among the Transformers: 2nd-highest Macro-F1 with ~9.4× fewer parameters than BERT-base.

- **Strongest (F1):** `gratitude` (`0.9219`), `love` (`0.8168`), `amusement` (`0.8061`), `remorse` (`0.7048`), `admiration` (`0.7001`).
- **Weakest (F1):** `grief` (`0.0000`, 2 test rows), `realization` (`0.2313`), `relief` (`0.2500`, 7 test rows), `annoyance` (`0.3132`), `disappointment` (`0.3247`).
