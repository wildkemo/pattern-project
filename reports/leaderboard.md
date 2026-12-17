# Model Evaluation & Comparison Leaderboard

Models evaluated: **8 / 8**

| Model | Track | Accuracy | Macro F1 | Weighted F1 | Top-3 Acc | Train Time (s) | CPU Latency (ms) | Parameters | Hardware |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Multinomial Naive Bayes (Custom) | From Scratch | 0.498 | 0.3876 | 0.4846 | 0.6969 | 4.81 | 1.429 | 1400028 | CPU (x86_64) |
| Softmax Logistic Regression (Custom) | From Scratch | 0.5649 | 0.4068 | 0.5485 | 0.8157 | 85.41 | 0.618 | 1400028 | CPU (x86_64) |
| Linear SVM (Custom) | From Scratch | 0.5741 | 0.426 | 0.5519 | 0.7902 | 42.04 | 0.56 | 1400028 | CPU (x86_64) |
| Bidirectional LSTM + Attention (Custom) | From Scratch | 0.5251 | 0.4534 | 0.5252 | 0.8011 | 153.91 | nan | 2318876 | GPU (NVIDIA L4) |
| BERT-base | Pretrained | 0.6148 | 0.4936 | 0.6064 | 0.8516 | 557.57 | nan | 109503772 | GPU (NVIDIA L4) |
| RoBERTa-base | Pretrained | 0.6203 | 0.4924 | 0.6126 | 0.8697 | 594.86 | nan | 124667164 | GPU (NVIDIA L4) |
| DistilBERT-base | Pretrained | 0.6166 | 0.4881 | 0.6084 | 0.8542 | 311.19 | nan | 66975004 | GPU (NVIDIA L4) |
| ALBERT-base-v2 | Pretrained | 0.6203 | 0.4932 | 0.6066 | 0.8556 | 848.81 | nan | 11705116 | GPU (NVIDIA L4) |
