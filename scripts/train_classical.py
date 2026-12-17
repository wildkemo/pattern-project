"""Train and evaluate all 3 custom from-scratch classical models locally on CPU."""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
from sklearn.metrics import f1_score

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import load_config, resolve_path, set_global_seed
from src.data.dataset import load_processed_splits
from src.data.vectorizer import CustomTfidfVectorizer
from src.evaluation.metrics import save_evaluation_artifacts
from src.models.custom_logreg import CustomSoftmaxLogisticRegression
from src.models.custom_nb import CustomMultinomialNB
from src.models.custom_svm import CustomLinearSVM


def benchmark_cpu_inference_ms(model, sample_texts: list[str], n_samples: int = 200) -> float:
    """Measure average single-sample CPU inference latency in milliseconds."""
    subset = sample_texts[:n_samples]
    # Warmup
    _ = model.predict_proba(subset[:5])
    t0 = time.perf_counter()
    for text in subset:
        _ = model.predict_proba([text])
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return elapsed_ms / max(len(subset), 1)


def main() -> None:
    cfg = load_config()
    seed = cfg["project"]["seed"]
    set_global_seed(seed)

    train_df, val_df, test_df, label_names = load_processed_splits()
    num_classes = len(label_names)
    artifacts_root = resolve_path(cfg["paths"]["artifacts_dir"])

    train_texts = train_df["text"].tolist()
    val_texts = val_df["text"].tolist()
    test_texts = test_df["text"].tolist()
    y_train = train_df["label_id"].to_numpy(dtype=np.int64)
    y_val = val_df["label_id"].to_numpy(dtype=np.int64)
    y_test = test_df["label_id"].to_numpy(dtype=np.int64)

    print("Fitting CustomTfidfVectorizer on train split only...")
    vec_cfg = cfg["vectorizer"]
    t_vec = time.perf_counter()
    vectorizer = CustomTfidfVectorizer(
        max_features=vec_cfg["max_features"],
        min_df=vec_cfg["min_df"],
        ngram_range=tuple(vec_cfg["ngram_range"]),
        sublinear_tf=vec_cfg["sublinear_tf"],
        lowercase=cfg["preprocessing"]["lowercase_for_classical"],
    )
    X_train = vectorizer.fit_transform(train_texts)
    X_val = vectorizer.transform(val_texts)
    X_test = vectorizer.transform(test_texts)
    vec_time = time.perf_counter() - t_vec
    print(f"  TF-IDF matrix shape: train={X_train.shape}, val={X_val.shape}, test={X_test.shape} ({vec_time:.2f}s)")

    # 1. Custom Multinomial / Complement Naive Bayes (tune alpha, prior_power, complement on val Macro-F1)
    print("\n[1/3] Training Custom Naive Bayes...")
    nb_cfg = cfg["classical_models"]["naive_bayes"]
    t0 = time.perf_counter()
    best_nb = None
    best_nb_params = {}
    best_val_f1 = -1.0
    for use_comp in nb_cfg.get("use_complement_options", [False, True]):
        for alpha in nb_cfg["alphas"]:
            for prior_power in nb_cfg.get("prior_powers", [1.0]):
                cand = CustomMultinomialNB(
                    alpha=alpha,
                    num_classes=num_classes,
                    prior_power=prior_power,
                    use_complement=use_comp,
                    vectorizer=vectorizer,
                )
                cand.fit_matrix(X_train, y_train)
                val_preds = np.argmax(cand.predict_proba_matrix(X_val), axis=1)
                vf1 = float(f1_score(y_val, val_preds, average="macro", zero_division=0))
                if vf1 > best_val_f1:
                    best_val_f1 = vf1
                    best_nb_params = {
                        "alpha": alpha,
                        "prior_power": prior_power,
                        "use_complement": use_comp,
                    }
                    best_nb = cand
    assert best_nb is not None
    best_temp = best_nb.calibrate_temperature(X_val, y_val)
    print(f"  Best NB params={best_nb_params} | calibrated_temp={best_temp:.5f} -> val Macro-F1={best_val_f1:.4f}")
    nb_train_time = time.perf_counter() - t0 + vec_time
    nb_dir = artifacts_root / best_nb.model_id
    best_nb.save(nb_dir)
    nb_proba = best_nb.predict_proba_matrix(X_test)
    nb_ms = benchmark_cpu_inference_ms(best_nb, test_texts)
    nb_metrics = save_evaluation_artifacts(
        nb_dir,
        model_id=best_nb.model_id,
        display_name=nb_cfg["display_name"],
        track=best_nb.track,
        y_true=y_test,
        y_proba=nb_proba,
        label_names=label_names,
        train_time_sec=nb_train_time,
        num_parameters=best_nb.num_parameters(),
        inference_ms_per_sample_cpu=nb_ms,
        extra={**best_nb_params, "val_macro_f1": round(best_val_f1, 4)},
    )
    print(f"  -> Test Acc={nb_metrics['accuracy']:.4f} | Macro-F1={nb_metrics['macro_f1']:.4f} | CPU={nb_ms:.2f}ms/sample")

    # 2. Custom Softmax Logistic Regression
    print("\n[2/3] Training Custom Softmax Logistic Regression...")
    lr_cfg = cfg["classical_models"]["logistic_regression"]
    t0 = time.perf_counter()
    logreg = CustomSoftmaxLogisticRegression(
        num_classes=num_classes,
        lr=lr_cfg["lr"],
        weight_decay=lr_cfg["weight_decay"],
        batch_size=lr_cfg["batch_size"],
        epochs=lr_cfg["epochs"],
        patience=lr_cfg["patience"],
        label_smoothing=lr_cfg.get("label_smoothing", 0.0),
        class_weight=lr_cfg["class_weight"],
        seed=seed,
        vectorizer=vectorizer,
    )
    logreg.fit_matrix(X_train, y_train, X_val, y_val)
    lr_train_time = time.perf_counter() - t0 + vec_time
    lr_dir = artifacts_root / logreg.model_id
    logreg.save(lr_dir)
    lr_proba = logreg.predict_proba_matrix(X_test)
    lr_ms = benchmark_cpu_inference_ms(logreg, test_texts)
    lr_metrics = save_evaluation_artifacts(
        lr_dir,
        model_id=logreg.model_id,
        display_name=lr_cfg["display_name"],
        track=logreg.track,
        y_true=y_test,
        y_proba=lr_proba,
        label_names=label_names,
        train_time_sec=lr_train_time,
        num_parameters=logreg.num_parameters(),
        inference_ms_per_sample_cpu=lr_ms,
        extra={"epochs_run": len(logreg.history_)},
    )
    print(f"  -> Test Acc={lr_metrics['accuracy']:.4f} | Macro-F1={lr_metrics['macro_f1']:.4f} | CPU={lr_ms:.2f}ms/sample")

    # 3. Custom Linear SVM
    print("\n[3/3] Training Custom Linear SVM (L2-Hinge OvR)...")
    svm_cfg = cfg["classical_models"]["linear_svm"]
    t0 = time.perf_counter()
    svm = CustomLinearSVM(
        num_classes=num_classes,
        lr=svm_cfg["lr"],
        reg_lambda=svm_cfg["reg_lambda"],
        batch_size=svm_cfg["batch_size"],
        epochs=svm_cfg["epochs"],
        patience=svm_cfg["patience"],
        class_weight=svm_cfg["class_weight"],
        seed=seed,
        vectorizer=vectorizer,
    )
    svm.fit_matrix(X_train, y_train, X_val, y_val)
    svm_temp = svm.calibrate_temperature(X_val, y_val)
    svm_train_time = time.perf_counter() - t0 + vec_time
    svm_dir = artifacts_root / svm.model_id
    svm.save(svm_dir)
    svm_proba = svm.predict_proba_matrix(X_test)
    svm_ms = benchmark_cpu_inference_ms(svm, test_texts)
    svm_metrics = save_evaluation_artifacts(
        svm_dir,
        model_id=svm.model_id,
        display_name=svm_cfg["display_name"],
        track=svm.track,
        y_true=y_test,
        y_proba=svm_proba,
        label_names=label_names,
        train_time_sec=svm_train_time,
        num_parameters=svm.num_parameters(),
        inference_ms_per_sample_cpu=svm_ms,
        extra={"epochs_run": len(svm.history_), "temperature": round(svm_temp, 5)},
    )
    print(f"  -> Test Acc={svm_metrics['accuracy']:.4f} | Macro-F1={svm_metrics['macro_f1']:.4f} | CPU={svm_ms:.2f}ms/sample")

    print("\nAll 3 custom classical models trained and saved to artifacts/.")


if __name__ == "__main__":
    main()
