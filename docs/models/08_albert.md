# ALBERT-base-v2 (`albert-base-v2`)

**Model ID:** `albert` · **Track:** Pretrained Transformer (compact) · **Parameters:** `11,705,116` (smallest Transformer) · **Source:** [hf_transformer.py](../../src/models/hf_transformer.py), [train_transformer.py](../../scripts/train_transformer.py)

## 1. Design Choices & Why

| Choice | Why |
| --- | --- |
| Single-label GoEmotions (`simplified`, 28 classes) | Keeps the task a clean 28-way classification problem across all 8 models (36,308 train / 4,548 val / 4,590 test after dropping multi-label rows). |
| Light text normalization (clean HTML/control chars, map URLs and Reddit handles to `<URL>`/`<USER>`/`<SUBREDDIT>`, keep punctuation & emojis) | Strips Reddit noise while keeping emotional signals like `!!!`, `???`, and emojis. |
| Factorized embeddings (`128`-dim projected up to `768`) | Avoids paying for a massive `30,000 x 768` word table, shrinking embedding parameters by ~6× relative to BERT-base. |
| Cross-layer weight sharing (1 Transformer layer reused 12×) | Cuts total size to **`11.7M` parameters** (~9.4× smaller than BERT-base) while keeping 12 passes of depth. Trade-off: it saves memory, *not* compute time, so training is actually the slowest of all 8 models. |
| SentencePiece Unigram tokenizer (`30,000` tokens, lowercased, `max_length = 128`) | Built-in tokenizer for `albert-base-v2`; strips accents, normalizes quotes, and handles rare words via subwords. |
| Slightly higher learning rate (`3e-5`) vs. BERT (`2e-5`) | Works better with ALBERT's shared-layer architecture during short 5-epoch fine-tuning. |
| `balanced_pow_0.25` class weights + label smoothing (`0.05`) | Gently boosts rare emotions (`4.26×` weight ratio between `grief` and `neutral`) and softens overconfidence on noisy labels. |
| `AdamW` + `10%` linear warmup/decay + AMP + grad clip (`1.0`) | Standard stable fine-tuning setup with faster GPU training; weight decay (`0.01`) skips `bias` and `LayerNorm.weight`. |
| Best-epoch selection by validation Macro-F1 (over 5 epochs) | Keeps the checkpoint with the strongest balance across rare and frequent emotions. |

## 2. How It Operates

1. The lightly cleaned comment is lowercased (with quotes normalized and accents stripped), split into SentencePiece subwords wrapped as `[CLS] tokens [SEP]`, and padded or truncated to 128 tokens.
2. Token, position, and segment embeddings live in a compact `128`-dim space and are linearly projected up to `768` dims.
3. The sequence passes **12 times in a row** through the **exact same** Transformer layer (12-head self-attention + `768 -> 3,072 -> 768` `gelu_new` block; saved config uses `0` hidden and attention dropout).
4. The final `[CLS]` vector goes through a `768 -> 768` `tanh` pooler and a `768 -> 28` linear layer to produce 28 emotion scores.
5. Softmax turns those scores into probabilities summing to 1, and the highest-scoring emotion is returned.

## 3. Training Procedure

- **Data:** Fine-tuned end-to-end on the 36,308 training comments (`seed = 42`, shuffled every epoch) with a newly initialized 28-class head.
- **Objective:** `balanced_pow_0.25`-weighted cross-entropy with `0.05` label smoothing.
- **Optimizer & schedule:** `AdamW` (`lr = 3e-5`, `weight_decay = 0.01` except `bias`/`LayerNorm.weight`), `batch_size = 32` train / `64` val (~1,135 steps/epoch), linear warmup for `10%` of total steps then linear decay to 0, gradient norm clipped at `1.0`, CUDA mixed precision (saved as `float32`).
- **Selection:** Trained for all **`5` epochs** (no early stopping). Validation Macro-F1 rose every epoch and peaked at **Epoch 5 (`0.5224`)**, which was saved.

| Epoch | 1 | 2 | 3 | 4 | 5 (kept) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Train Loss | `2.3425` | `1.7570` | `1.5502` | `1.3456` | `1.1537` |
| Val Macro F1 | `0.4353` | `0.5017` | `0.5119` | `0.5219` | **`0.5224`** |

- **Runtime:** **`1,064.08 s`** (~17.7 min, **slowest overall**) on **`GPU (NVIDIA L4)`**.

## 4. Evaluation Results

Tested on the 4,590 single-label test comments (`artifacts/albert/metrics.json`):

| Accuracy | Macro F1 | Weighted F1 | Top-3 Acc | CPU Latency |
| ---: | ---: | ---: | ---: | ---: |
| `0.6135` | `0.5183` | `0.6096` | `0.8556` | Not measured (GPU run) |

Best accuracy-per-parameter Transformer: 2nd-highest Macro-F1 despite being ~9.4× smaller than BERT-base.

- **Strongest (F1):** `gratitude` (`0.9219`), `love` (`0.8168`), `amusement` (`0.8061`), `remorse` (`0.7048`), `admiration` (`0.7001`).
- **Weakest (F1):** `grief` (`0.0000`, 2 test rows), `realization` (`0.2313`), `relief` (`0.2500`, 7 test rows), `annoyance` (`0.3132`), `disappointment` (`0.3247`).
