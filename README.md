# Text Emotion Classification — Pattern Recognition Project

Fine-grained 28-class (27 emotions + neutral) single-label emotion classification on Google's **GoEmotions** dataset, comparing **4 custom from-scratch models** against **4 pretrained Transformers** under a single fair evaluation plan.

## Models Compared (8 Total)
- **Track 01 — Custom From Scratch (NumPy/SciPy & PyTorch):**
  1. `naive_bayes` — Custom Multinomial Naive Bayes (NumPy/SciPy sparse)
  2. `logistic_regression` — Custom Multiclass Softmax Logistic Regression (Mini-batch Adam + L2)
  3. `linear_svm` — Custom Multiclass Linear SVM (One-vs-Rest L2-Hinge Loss)
  4. `bilstm` — Custom 2-Layer Bidirectional LSTM with Learned Attention Pooling (PyTorch)
- **Track 02 — Pretrained Transformers (HuggingFace, fine-tuned on Colab/Kaggle GPU):**
  5. `bert` — `bert-base-uncased`
  6. `roberta` — `roberta-base`
  7. `distilbert` — `distilbert-base-uncased`
  8. `albert` — `albert-base-v2`

## Quickstart (Local Machine)

```bash
# 1. Activate environment
source .venv/bin/activate

# 2. Download & prepare deterministic single-label GoEmotions splits
python scripts/prepare_data.py

# 3. Run unit tests (preprocessing + custom model math parity vs scikit-learn)
pytest -v

# 4. Train all 3 custom classical models locally on CPU
python scripts/train_classical.py

# 5. Generate leaderboard CSV, Markdown table & comparison plots in reports/
python scripts/generate_report.py

# 6. Launch offline-ready 4-tab Streamlit GUI
streamlit run app.py
```

## Training Heavy Models on Google Colab / Kaggle GPU
1. Upload the repository (or zip `src/`, `configs/`, `scripts/`) to Google Colab or Kaggle with a **T4 / P100 GPU** runtime.
2. Open and run:
   - `notebooks/02_colab_train_bilstm.ipynb` (~5–8 min on T4 GPU)
   - `notebooks/03_colab_train_transformers.ipynb` (~25 min total for all 4 Transformers on T4 GPU, or split across teammates using `--model bert|roberta|distilbert|albert`)
3. Download the generated `artifacts/<model_id>/` folders into your local `artifacts/` directory.
4. Run local CPU inference benchmarking and regenerate the master report:
   ```bash
   python src/evaluation/benchmark.py
   python scripts/generate_report.py
   ```
5. Launch `streamlit run app.py` — all 8 models will automatically appear in the Live Predictor, Model Arena, and Evaluation Dashboard (works 100% offline!).
