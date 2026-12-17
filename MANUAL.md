# Script & Command Manual

## 1. Activate Virtual Environment
```bash
source .venv/bin/activate
```

## 2. Download & Prepare Dataset Splits (GoEmotions Single-Label)
```bash
python scripts/prepare_data.py
```

## 3. Run Unit Tests (Preprocessing, Custom Models, Bi-LSTM)
```bash
pytest -v
```

## 4. Train Custom Classical Models (Naive Bayes, Logistic Regression, Linear SVM — Local CPU)
```bash
python scripts/train_classical.py
```

## 5. Train Custom Bi-LSTM + Attention (Colab/Kaggle GPU Recommended)
```bash
# Full training
python scripts/train_bilstm.py

# Quick smoke test (optional)
python scripts/train_bilstm.py --epochs 2 --max-samples 2000
```
Notebook version: `notebooks/02_colab_train_bilstm.ipynb`

## 6. Fine-Tune Pretrained Transformers (Colab/Kaggle GPU Recommended)
```bash
# Train all 4 Transformers
python scripts/train_transformer.py --model all

# Or train individually (e.g., split across teammates)
python scripts/train_transformer.py --model bert
python scripts/train_transformer.py --model roberta
python scripts/train_transformer.py --model distilbert
python scripts/train_transformer.py --model albert
```
Notebook version: `notebooks/03_colab_train_transformers.ipynb`

## 7. Benchmark CPU Inference Latency Across All Local Artifacts
```bash
python src/evaluation/benchmark.py
```

## 8. Generate Comparison Leaderboard & Charts (`reports/`)
```bash
python scripts/generate_report.py
```

## 9. Launch Offline Streamlit GUI
```bash
streamlit run app.py
```
