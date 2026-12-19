# Softmax Logistic Regression

**Model ID:** `logistic_regression` · **Track:** From scratch · **Parameters:** `1,400,028`

## 1. Design Choices & Why

| Choice | Why |
| --- | --- |
| Single-label GoEmotions (`simplified`, 28 classes) | Keeps the task a clean 28-way classification problem across all 8 models (36,308 train / 4,548 val / 4,590 test). |
| Light text cleanup (keep punctuation, emojis, map URLs/handles to placeholders) | Removes Reddit noise while preserving emotional signals like `!!!`, `???`, and emojis. |
| TF-IDF with unigrams + bigrams (lowercased, `min_df=2`, top 50,000 terms) | Gives a strong bag-of-phrases representation that captures short expressions while normalizing comment length. |
| Discriminative softmax classifier over Naive Bayes | Learns all 28 emotions *together* to directly distinguish competing classes rather than assuming words act independently. |
| Square-root inverse-frequency class weighting (`balanced_sqrt`) | Heavily raises the importance of rare emotions (`grief` weighs `18.13×` more than `neutral`) to boost Macro-F1 without letting extreme weights destabilize training. |
| Light L2 regularization (`1e-5`) and no label smoothing | Keeps word weights from growing too large while preserving clear probability separation between classes. |
| Adaptive mini-batch optimization (Adam) + cosine LR decay | Smoothly balances noisy sparse text updates and gradually settles into a good minimum. |
| Early stopping on validation Macro-F1 (`patience = 6`) | Stops overfitting and selects the model with the best rare-vs-frequent class balance. |

## 2. How This Type of Model Learns

Logistic Regression is a **discriminative, error-driven linear** learner. Instead of counting how often words appear in each class separately, it starts blind and repeatedly adjusts a single weight per `(term, emotion)` pair based on the mistakes it makes.

- On each batch of training comments, it predicts a probability distribution across all 28 emotions and compares it to the true label.
- When it gives too little probability to the right emotion (or too much to a wrong one), it nudges the weights of the words in that comment: **up** for the true emotion, **down** for the competing ones.
- Because all 28 classes share one softmax competition, ambiguous words naturally get pushed toward the emotions where they are most diagnostic.
- Its main ceiling is structural: it combines word evidence linearly, so it cannot understand complex sentence structure, sarcasm, or long-range negation.

## 3. How It Operates

1. The comment is lightly cleaned, lowercased, and represented as a TF-IDF vector over the 50,000 learned words and two-word phrases (11,095 unigrams, 38,905 bigrams).
2. Each emotion keeps one weight per term plus one baseline bias.
3. For a new comment, the model adds up the weights of the active terms (scaled by their TF-IDF values) plus the bias to get 28 raw scores.
4. Softmax converts those scores into probabilities summing to 1, and the emotion with the highest probability is predicted.

## 4. Training Procedure

- **Data:** Feature vocabulary and model weights were learned from the 36,308 training comments, starting all weights at zero.
- **Objective:** `balanced_sqrt`-weighted cross-entropy loss with light L2 regularization (`1e-5` on weights).
- **Optimization:** Mini-batch Adam (batch size `256`), starting learning rate `0.02` with smooth cosine decay toward 5% of that rate over up to `40` epochs.
- **Stopping & runtime:** Monitored Macro-F1 on the 4,548 validation comments after each epoch. Stopped early at **epoch `30` of `40`** (restoring the best checkpoint) after **`85.92 s`**.

## 5. Evaluation Results

Tested on the 4,590 single-label test comments (`artifacts/logistic_regression/metrics.json`):

| Accuracy | Macro F1 | Weighted F1 | Top-3 Acc | CPU Latency |
| ---: | ---: | ---: | ---: | ---: |
| `0.5649` | `0.4068` | `0.5485` | `0.8157` | `0.942 ms/sample` |

- **Strongest (F1):** `gratitude` (`0.9044`), `love` (`0.8107`), `amusement` (`0.7548`), `remorse` (`0.6882`), `neutral` (`0.6466`).
- **Weakest (F1):** `grief` (`0.0000`, 2 test rows), `pride` (`0.0000`, 7 test rows), `relief` (`0.0000`, 7 test rows), `nervousness` (`0.1250`), `disappointment` (`0.1746`).
