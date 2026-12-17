"""Offline-ready 4-Tab Streamlit GUI for Text Emotion Classification (8 Models).

Tabs:
  1. Live Emotion Predictor (single comment + batch testing + preprocessing preview)
  2. Side-by-Side Model Arena (compare multiple/all models live on the same input)
  3. Evaluation & Comparison Dashboard (leaderboard, trade-off plot, confusion matrix, per-class F1)
  4. Dataset & Preprocessing Explorer (GoEmotions distribution, retention stats, live normalizer)
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.metrics import confusion_matrix

from src.config import load_config, resolve_path
from src.data.preprocess import normalize_text
from src.evaluation.compare import build_leaderboard_df, load_all_metrics
from src.inference.registry import ModelRegistry

st.set_page_config(
    page_title="Text Emotion Classification — 8-Model Studio",
    page_icon="🎭",
    layout="wide",
)

EMOTION_EMOJI = {
    "admiration": "🌟", "amusement": "😂", "anger": "😠", "annoyance": "😒",
    "approval": "👍", "caring": "🤗", "confusion": "😕", "curiosity": "🧐",
    "desire": "✨", "disappointment": "😞", "disapproval": "👎", "disgust": "🤢",
    "embarrassment": "😳", "excitement": "🤩", "fear": "😨", "gratitude": "🙏",
    "grief": "🖤", "joy": "😄", "love": "❤️", "nervousness": "😬",
    "optimism": "🌤️", "pride": "🏆", "realization": "💡", "relief": "😌",
    "remorse": "😔", "sadness": "😢", "surprise": "😮", "neutral": "😐",
}

PRESET_EXAMPLES = [
    "I finally finished it! Best day of my entire semester!!!",
    "Thank you so much for helping me debug this at 2am, you're a lifesaver.",
    "Wait... did they actually cancel the exam or is this a joke?",
    "I'm really sorry I let everyone down, I should have checked twice.",
    "This is completely unacceptable and honestly infuriating.",
    "I miss my grandfather every single day since he passed away.",
    "The meeting is scheduled for Thursday at 3:00 PM in room 204.",
    "Oh wow, I didn't expect that twist at the end at all!",
]


@st.cache_resource
def get_registry(max_transformers: int) -> ModelRegistry:
    cfg = load_config()
    return ModelRegistry(
        artifacts_dir=resolve_path(cfg["paths"]["artifacts_dir"]),
        max_transformers_in_ram=max_transformers,
    )


@st.cache_data
def get_label_names() -> list[str]:
    cfg = load_config()
    label_map_path = resolve_path(cfg["paths"]["processed_data_dir"]) / "label_map.json"
    if label_map_path.exists():
        with label_map_path.open("r", encoding="utf-8") as f:
            return json.load(f)["labels"]
    return cfg["labels"]


@st.cache_data
def get_dataset_summary() -> dict | None:
    cfg = load_config()
    p = resolve_path(cfg["paths"]["processed_data_dir"]) / "dataset_summary.json"
    if p.exists():
        with p.open("r", encoding="utf-8") as f:
            return json.load(f)
    return None


def predict_single(registry: ModelRegistry, model_id: str, raw_text: str, quantize_int8: bool) -> dict:
    cleaned = normalize_text(raw_text)
    model = registry.get_model(model_id, quantize_int8=quantize_int8)
    t0 = time.perf_counter()
    probs = model.predict_proba([cleaned])[0]
    latency_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "cleaned": cleaned,
        "probs": probs,
        "pred_id": int(np.argmax(probs)),
        "latency_ms": latency_ms,
    }


def main() -> None:
    cfg = load_config()
    labels = get_label_names()

    # Sidebar settings
    st.sidebar.title("⚙️ Runtime Controls")
    max_tf_ram = st.sidebar.slider(
        "Max Transformers cached in RAM",
        min_value=1,
        max_value=4,
        value=2,
        help="LRU cache limit for heavy Transformer models to keep laptop RAM safe.",
    )
    quantize_int8 = st.sidebar.toggle(
        "Dynamic INT8 Quantization (CPU)",
        value=False,
        help="Applies PyTorch dynamic int8 quantization to Transformers for faster CPU inference.",
    )
    registry = get_registry(max_tf_ram)
    available_models = registry.list_available_models()
    model_map = {m["model_id"]: m for m in available_models}

    if st.sidebar.button("🧹 Clear Transformer RAM Cache"):
        registry.clear_transformer_cache()
        st.sidebar.success("Cleared cached Transformers.")

    st.sidebar.divider()
    st.sidebar.markdown(f"**Loaded Artifacts:** `{len(available_models)} / 8` models ready")
    for m in available_models:
        badge = "🔧 Custom" if m["track"] == "custom" else "🤖 Pretrained"
        st.sidebar.caption(f"{badge} — {m['display_name']}")

    st.title("🎭 Text Emotion Classification Studio")
    st.caption(
        "Pattern Recognition Project • GoEmotions (27 emotions + neutral) • "
        "From-Scratch Classical & Bi-LSTM vs. Pretrained Transformers"
    )

    tab1, tab2, tab3, tab4 = st.tabs(
        [
            "⚡ Live Emotion Predictor",
            "⚔️ Side-by-Side Model Arena",
            "📊 Evaluation & Comparison Dashboard",
            "🗂️ Dataset & Preprocessing Explorer",
        ]
    )

    # ------------------------------------------------------------------
    # TAB 1: Live Emotion Predictor
    # ------------------------------------------------------------------
    with tab1:
        if not available_models:
            st.warning("No trained model artifacts found in `artifacts/`. Run `scripts/train_classical.py` first.")
        else:
            col_left, col_right = st.columns([3, 2])
            with col_left:
                preset = st.selectbox("Quick test presets (optional)", ["— Custom input —"] + PRESET_EXAMPLES)
                default_text = "" if preset == "— Custom input —" else preset
                user_text = st.text_area(
                    "Enter a comment to classify in real time:",
                    value=default_text,
                    height=110,
                    placeholder="Type any English comment, tweet, or Reddit post...",
                )
            with col_right:
                selected_id = st.selectbox(
                    "Select Model",
                    options=list(model_map.keys()),
                    format_func=lambda k: model_map[k]["display_name"],
                )
                top_k = st.slider("Top-K emotions to display", 3, 10, 5)
                run_btn = st.button("🚀 Predict Emotion", type="primary", use_container_width=True)

            if run_btn and user_text.strip():
                with st.spinner(f"Running {model_map[selected_id]['display_name']}..."):
                    res = predict_single(registry, selected_id, user_text, quantize_int8)

                pred_label = labels[res["pred_id"]]
                pred_conf = float(res["probs"][res["pred_id"]])
                emoji = EMOTION_EMOJI.get(pred_label, "🎭")

                m1, m2, m3 = st.columns(3)
                m1.metric("Predicted Emotion", f"{emoji} {pred_label.upper()}")
                m2.metric("Confidence", f"{pred_conf * 100:.1f}%")
                m3.metric("Inference Latency", f"{res['latency_ms']:.2f} ms")

                with st.expander("View shared preprocessed text"):
                    st.code(res["cleaned"], language=None)

                top_idx = np.argsort(res["probs"])[::-1][:top_k]
                chart_df = pd.DataFrame(
                    {
                        "Emotion": [f"{EMOTION_EMOJI.get(labels[i], '')} {labels[i]}" for i in top_idx],
                        "Probability": [float(res["probs"][i]) for i in top_idx],
                    }
                )
                fig = px.bar(
                    chart_df[::-1],
                    x="Probability",
                    y="Emotion",
                    orientation="h",
                    range_x=[0, 1],
                    text=chart_df[::-1]["Probability"].map(lambda p: f"{p*100:.1f}%"),
                    color="Probability",
                    color_continuous_scale="Reds",
                )
                fig.update_layout(height=320, showlegend=False, coloraxis_showscale=False)
                st.plotly_chart(fig, use_container_width=True)

            st.divider()
            st.subheader("📋 Real-Time Batch Testing")
            batch_input = st.text_area(
                "Paste multiple comments (one per line) for live batch prediction:",
                height=110,
                placeholder="I love this!\nThis makes me so angry.\nNot sure what to think about that.",
            )
            if st.button("Run Batch Prediction") and batch_input.strip():
                lines = [ln.strip() for ln in batch_input.splitlines() if ln.strip()]
                cleaned_lines = [normalize_text(ln) for ln in lines]
                model = registry.get_model(selected_id, quantize_int8=quantize_int8)
                t0 = time.perf_counter()
                probs = model.predict_proba(cleaned_lines)
                total_ms = (time.perf_counter() - t0) * 1000.0
                pred_ids = np.argmax(probs, axis=1)
                batch_df = pd.DataFrame(
                    {
                        "Comment": lines,
                        "Predicted Emotion": [f"{EMOTION_EMOJI.get(labels[i], '')} {labels[i]}" for i in pred_ids],
                        "Confidence": [f"{probs[r, pred_ids[r]]*100:.1f}%" for r in range(len(lines))],
                    }
                )
                st.caption(f"Processed {len(lines)} comments in {total_ms:.1f} ms ({total_ms/len(lines):.2f} ms/comment)")
                st.dataframe(batch_df, use_container_width=True, hide_index=True)

    # ------------------------------------------------------------------
    # TAB 2: Side-by-Side Model Arena
    # ------------------------------------------------------------------
    with tab2:
        if not available_models:
            st.warning("No trained model artifacts found yet.")
        else:
            arena_text = st.text_area(
                "Enter one comment to compare across multiple models simultaneously:",
                value=PRESET_EXAMPLES[0],
                height=90,
            )
            chosen_ids = st.multiselect(
                "Models to compare",
                options=list(model_map.keys()),
                default=list(model_map.keys())[: min(4, len(model_map))],
                format_func=lambda k: model_map[k]["display_name"],
            )
            if st.button("⚔️ Compare Selected Models", type="primary") and arena_text.strip() and chosen_ids:
                rows = []
                for mid in chosen_ids:
                    with st.spinner(f"Running {model_map[mid]['display_name']}..."):
                        res = predict_single(registry, mid, arena_text, quantize_int8)
                    top3 = np.argsort(res["probs"])[::-1][:3]
                    top1_lbl = labels[top3[0]]
                    rows.append(
                        {
                            "Model": model_map[mid]["display_name"],
                            "Track": "From Scratch" if model_map[mid]["track"] == "custom" else "Pretrained",
                            "Top-1 Emotion": f"{EMOTION_EMOJI.get(top1_lbl, '')} {top1_lbl}",
                            "Confidence": round(float(res["probs"][top3[0]]) * 100, 1),
                            "Top-3 Predictions": ", ".join(
                                f"{labels[i]} ({res['probs'][i]*100:.0f}%)" for i in top3
                            ),
                            "Latency (ms)": round(res["latency_ms"], 2),
                        }
                    )
                res_df = pd.DataFrame(rows)
                st.dataframe(res_df, use_container_width=True, hide_index=True)

                fig = px.bar(
                    res_df,
                    x="Model",
                    y="Latency (ms)",
                    color="Track",
                    text="Latency (ms)",
                    title="Live CPU Inference Latency Comparison",
                )
                st.plotly_chart(fig, use_container_width=True)

    # ------------------------------------------------------------------
    # TAB 3: Evaluation & Comparison Dashboard
    # ------------------------------------------------------------------
    with tab3:
        metrics_list = load_all_metrics()
        if not metrics_list:
            st.info("No evaluation metrics found in `artifacts/*/metrics.json` yet.")
        else:
            lb_df = build_leaderboard_df(metrics_list)
            st.subheader(f"🏆 Test-Set Leaderboard ({len(lb_df)} / 8 Models Evaluated)")
            st.dataframe(lb_df.drop(columns=["model_id"]), use_container_width=True, hide_index=True)

            c1, c2 = st.columns(2)
            with c1:
                melted = lb_df.melt(
                    id_vars=["Model", "Track"],
                    value_vars=["Accuracy", "Macro F1", "Weighted F1"],
                    var_name="Metric",
                    value_name="Score",
                )
                fig_bar = px.bar(
                    melted,
                    x="Model",
                    y="Score",
                    color="Metric",
                    barmode="group",
                    range_y=[0, 1],
                    title="Accuracy vs. Macro-F1 vs. Weighted-F1",
                )
                st.plotly_chart(fig_bar, use_container_width=True)

            with c2:
                lat_df = lb_df.dropna(subset=["CPU Latency (ms)"])
                if not lat_df.empty:
                    fig_trade = px.scatter(
                        lat_df,
                        x="CPU Latency (ms)",
                        y="Macro F1",
                        color="Track",
                        size="Accuracy",
                        text="Model",
                        log_x=True,
                        title="Trade-Off: Macro-F1 vs. CPU Inference Latency",
                    )
                    fig_trade.update_traces(textposition="top center")
                    st.plotly_chart(fig_trade, use_container_width=True)
                else:
                    st.info("Run `python src/evaluation/benchmark.py` to populate CPU latency trade-off plot.")

            st.divider()
            st.subheader("🔍 Per-Emotion F1 & Confusion Matrix")
            eval_ids = [m["model_id"] for m in metrics_list]
            eval_names = {m["model_id"]: m["display_name"] for m in metrics_list}
            sel_eval = st.selectbox("Inspect model", eval_ids, format_func=lambda k: eval_names[k])

            chosen_m = next(m for m in metrics_list if m["model_id"] == sel_eval)
            pc_df = pd.DataFrame(
                {"Emotion": list(chosen_m["per_class_f1"].keys()), "F1": list(chosen_m["per_class_f1"].values())}
            ).sort_values("F1", ascending=True)
            fig_pc = px.bar(
                pc_df,
                x="F1",
                y="Emotion",
                orientation="h",
                range_x=[0, 1],
                title=f"Per-Class F1 — {chosen_m['display_name']}",
                color="F1",
                color_continuous_scale="Viridis",
            )
            fig_pc.update_layout(height=680, coloraxis_showscale=False)
            st.plotly_chart(fig_pc, use_container_width=True)

            preds_path = resolve_path(cfg["paths"]["artifacts_dir"]) / sel_eval / "test_predictions.npz"
            if preds_path.exists():
                preds = np.load(preds_path)
                cm = confusion_matrix(preds["y_true"], preds["y_pred"], labels=list(range(len(labels))))
                cm_norm = cm.astype(np.float32) / np.maximum(cm.sum(axis=1, keepdims=True), 1)
                fig_cm = go.Figure(
                    data=go.Heatmap(
                        z=np.round(cm_norm, 2),
                        x=labels,
                        y=labels,
                        colorscale="Blues",
                    )
                )
                fig_cm.update_layout(
                    title=f"Normalized Confusion Matrix — {chosen_m['display_name']}",
                    xaxis_title="Predicted",
                    yaxis_title="True",
                    height=680,
                )
                st.plotly_chart(fig_cm, use_container_width=True)

    # ------------------------------------------------------------------
    # TAB 4: Dataset & Preprocessing Explorer
    # ------------------------------------------------------------------
    with tab4:
        summary = get_dataset_summary()
        if summary is None:
            st.warning("Run `python scripts/prepare_data.py` to generate dataset statistics.")
        else:
            st.subheader("GoEmotions Single-Label Split Retention")
            split_rows = []
            for sname, sstats in summary["splits"].items():
                split_rows.append(
                    {
                        "Split": sname.upper(),
                        "Raw Rows": sstats["raw_rows"],
                        "Retained Single-Label": sstats["retained_single_label_rows"],
                        "Dropped Multi-Label": sstats["dropped_multi_label_rows"],
                        "Retention Rate": f"{sstats['retention_rate']*100:.1f}%",
                    }
                )
            st.dataframe(pd.DataFrame(split_rows), use_container_width=True, hide_index=True)

            train_counts = summary["splits"]["train"]["class_counts"]
            dist_df = pd.DataFrame(
                {"Emotion": list(train_counts.keys()), "Count": list(train_counts.values())}
            ).sort_values("Count", ascending=False)
            fig_dist = px.bar(
                dist_df,
                x="Emotion",
                y="Count",
                title="Training Split Class Distribution (28 Classes — Imbalanced)",
                color="Count",
                color_continuous_scale="Teal",
            )
            fig_dist.update_layout(coloraxis_showscale=False)
            st.plotly_chart(fig_dist, use_container_width=True)

        st.divider()
        st.subheader("🧪 Live Shared Preprocessing Inspector")
        sample_raw = st.text_input(
            "Test the shared normalizer:",
            value="OMG!!! Check https://reddit.com/r/MachineLearning with u/researcher &amp; smile 😄",
        )
        st.code(normalize_text(sample_raw), language=None)


if __name__ == "__main__":
    main()
