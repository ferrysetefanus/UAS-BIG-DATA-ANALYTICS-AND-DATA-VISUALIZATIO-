"""
Tahap 5: Interpretasi Hasil, Error Analysis & Analisis Trade-off Big Data
Input:
  - models/linear_svc.joblib & data/processed/tfidf_vectorizer.joblib
  - data/processed/test_predictions.parquet
  - reports/modeling_results.json
Output:
  - reports/interpretation_summary.json
  - reports/figures/static/fig07_top_tfidf_features_linearsvc.png (300 DPI)
  - reports/figures/static/fig08_error_pairs_comparison.png (300 DPI)
  - reports/figures/interactive/tradeoff_accuracy_vs_speed.html (Plotly)
"""

import json
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.express as px
import seaborn as sns


LABEL_NAMES = ["sadness", "joy", "love", "anger", "fear", "surprise"]
PALETTE = {
    "sadness": "#4C72B0",
    "joy": "#55A868",
    "love": "#DD8452",
    "anger": "#C44E52",
    "fear": "#8172B3",
    "surprise": "#CCB974",
}


def extract_top_features(vectorizer, clf, top_n: int = 10) -> dict:
    """Mengambil top N fitur TF-IDF paling berpengaruh per kelas dari LinearSVC."""
    feature_names = np.asarray(vectorizer.get_feature_names_out())
    top_features = {}
    for idx, emotion in enumerate(LABEL_NAMES):
        coefs = clf.coef_[idx]
        top_idx = coefs.argsort()[::-1][:top_n]
        top_features[emotion] = [
            {"feature": str(feature_names[i]), "weight": round(float(coefs[i]), 4)}
            for i in top_idx
        ]
    return top_features


def analyze_errors(pred_df: pd.DataFrame) -> dict:
    """Menganalisis pola kesalahan prediksi antar model dan contoh kasus salah."""
    n_total = len(pred_df)
    y_true = pred_df["label"].values

    err_lr = pred_df["pred_logreg"].values != y_true
    err_svm = pred_df["pred_linearsvc"].values != y_true
    err_bilstm = pred_df["pred_bilstm"].values != y_true

    # Pasangan error terbanyak (Actual -> Predicted)
    def top_error_pairs(col_pred: str, top_k: int = 8) -> list[dict]:
        err_sub = pred_df[pred_df[col_pred] != pred_df["label"]].copy()
        err_sub["actual"] = err_sub["label"].map(dict(enumerate(LABEL_NAMES)))
        err_sub["predicted"] = err_sub[col_pred].map(dict(enumerate(LABEL_NAMES)))
        pairs = (
            err_sub.groupby(["actual", "predicted"])
            .size()
            .reset_index(name="count")
            .sort_values("count", ascending=False)
            .head(top_k)
        )
        return [
            {
                "pair": f"{r['actual']} -> {r['predicted']}",
                "actual": r["actual"],
                "predicted": r["predicted"],
                "count": int(r["count"]),
            }
            for _, r in pairs.iterrows()
        ]

    # Contoh tweet yang salah di BiLSTM untuk top 4 error pairs
    bilstm_err_df = pred_df[err_bilstm].copy()
    bilstm_err_df["actual"] = bilstm_err_df["label"].map(dict(enumerate(LABEL_NAMES)))
    bilstm_err_df["predicted"] = bilstm_err_df["pred_bilstm"].map(dict(enumerate(LABEL_NAMES)))
    bilstm_top_pairs = top_error_pairs("pred_bilstm", top_k=6)

    sample_errors = []
    for p in bilstm_top_pairs[:4]:
        sub = bilstm_err_df[
            (bilstm_err_df["actual"] == p["actual"])
            & (bilstm_err_df["predicted"] == p["predicted"])
        ].head(2)
        for _, row in sub.iterrows():
            sample_errors.append(
                {
                    "text": row["text"],
                    "actual": row["actual"],
                    "bilstm_pred": row["predicted"],
                    "linearsvc_pred": LABEL_NAMES[int(row["pred_linearsvc"])],
                }
            )

    # Kasus di mana BiLSTM benar tapi kedua model TF-IDF salah
    bilstm_wins_mask = (~err_bilstm) & err_lr & err_svm
    bilstm_wins_samples = [
        {
            "text": row["text"],
            "actual": LABEL_NAMES[int(row["label"])],
            "logreg_pred": LABEL_NAMES[int(row["pred_logreg"])],
            "linearsvc_pred": LABEL_NAMES[int(row["pred_linearsvc"])],
        }
        for _, row in pred_df[bilstm_wins_mask].head(5).iterrows()
    ]

    return {
        "total_test_samples": int(n_total),
        "error_counts": {
            "logreg_errors": int(err_lr.sum()),
            "linearsvc_errors": int(err_svm.sum()),
            "bilstm_errors": int(err_bilstm.sum()),
            "all_three_wrong": int((err_lr & err_svm & err_bilstm).sum()),
            "bilstm_right_tfidf_both_wrong": int(bilstm_wins_mask.sum()),
        },
        "top_error_pairs": {
            "linearsvc": top_error_pairs("pred_linearsvc", top_k=8),
            "bilstm": bilstm_top_pairs,
        },
        "bilstm_sample_errors": sample_errors,
        "bilstm_wins_over_tfidf_samples": bilstm_wins_samples,
    }


def compute_big_data_tradeoff(modeling_results: list[dict], n_test: int) -> list[dict]:
    """Menghitung throughput inferensi (tweet/detik) dan rasio trade-off."""
    rows = []
    for r in modeling_results:
        inf_sec = max(float(r["inference_time_sec"]), 1e-6)
        throughput = round(n_test / inf_sec, 1)
        rows.append(
            {
                "model_name": r["model_name"],
                "accuracy_pct": round(r["accuracy"] * 100, 2),
                "f1_macro": r["f1_macro"],
                "train_time_sec": r["train_time_sec"],
                "inference_time_sec": r["inference_time_sec"],
                "inference_throughput_tweets_per_sec": throughput,
            }
        )
    return rows


def plot_top_tfidf_features(top_features: dict, out_dir: Path) -> None:
    """Grafik statis 300 DPI: Top 10 fitur TF-IDF paling berpengaruh per kelas."""
    sns.set_theme(style="whitegrid")
    fig, axes = plt.subplots(2, 3, figsize=(15, 9))
    axes = axes.ravel()

    for ax, emotion in zip(axes, LABEL_NAMES):
        items = top_features[emotion][:10][::-1]
        terms = [x["feature"] for x in items]
        weights = [x["weight"] for x in items]
        ax.barh(terms, weights, color=PALETTE[emotion], edgecolor="#222222", linewidth=0.4)
        ax.set_title(f"Top 10 Fitur TF-IDF: {emotion.capitalize()}", fontsize=11, fontweight="bold")
        ax.set_xlabel("Bobot Koefisien LinearSVC")

    fig.suptitle("Interpretasi Fitur Kata/Bigram Paling Berpengaruh per Kelas Emosi (Linear SVM)", fontsize=13.5, fontweight="bold", y=1.01)
    plt.tight_layout()
    fig.savefig(out_dir / "fig07_top_tfidf_features_linearsvc.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_error_pairs_comparison(error_analysis: dict, out_dir: Path) -> None:
    """Grafik statis 300 DPI: Top 6 pasangan kesalahan prediksi (LinearSVC vs BiLSTM)."""
    sns.set_theme(style="whitegrid")
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    for ax, key, title, color in [
        (axes[0], "linearsvc", "Top 6 Pasangan Kesalahan: Linear SVM (TF-IDF)", "#4C72B0"),
        (axes[1], "bilstm", "Top 6 Pasangan Kesalahan: BiLSTM (PyTorch)", "#55A868"),
    ]:
        items = error_analysis["top_error_pairs"][key][:6][::-1]
        pairs = [x["pair"] for x in items]
        counts = [x["count"] for x in items]
        bars = ax.barh(pairs, counts, color=color, edgecolor="#222222", linewidth=0.5)
        for bar, cnt in zip(bars, counts):
            ax.text(cnt + 2, bar.get_y() + bar.get_height() / 2, str(cnt), va="center", fontsize=9, fontweight="bold")
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_xlabel("Jumlah Kesalahan pada Data Uji (n = 37.153)")
        ax.set_xlim(0, max(counts) * 1.18)

    plt.tight_layout()
    fig.savefig(out_dir / "fig08_error_pairs_comparison.png", dpi=300)
    plt.close(fig)


def plot_interactive_tradeoff(tradeoff_rows: list[dict], out_dir: Path) -> None:
    """Grafik interaktif Plotly: Trade-off Macro F1 vs Kecepatan Inferensi (log scale)."""
    df_t = pd.DataFrame(tradeoff_rows)
    fig = px.scatter(
        df_t,
        x="inference_throughput_tweets_per_sec",
        y="f1_macro",
        size="train_time_sec",
        color="model_name",
        text="model_name",
        log_x=True,
        hover_data=["accuracy_pct", "train_time_sec", "inference_time_sec"],
        title="Trade-off Big Data: Macro F1-Score vs Throughput Inferensi (Tweets/Detik, Skala Log)",
    )
    fig.update_traces(textposition="top center")
    fig.update_layout(
        xaxis_title="Throughput Inferensi (Tweets / Detik, skala log)",
        yaxis_title="Macro F1-Score",
        showlegend=False,
        height=480,
    )
    fig.write_html(out_dir / "tradeoff_accuracy_vs_speed.html", include_plotlyjs="cdn")


def main() -> None:
    project_root = Path(__file__).resolve().parent.parent
    processed_dir = project_root / "data" / "processed"
    models_dir = project_root / "models"
    static_dir = project_root / "reports" / "figures" / "static"
    interactive_dir = project_root / "reports" / "figures" / "interactive"
    out_json = project_root / "reports" / "interpretation_summary.json"

    print("[INFO] Memuat model LinearSVC, vectorizer, hasil pemodelan, dan prediksi data uji...")
    vectorizer = joblib.load(processed_dir / "tfidf_vectorizer.joblib")
    svm_model = joblib.load(models_dir / "linear_svc.joblib")
    pred_df = pd.read_parquet(processed_dir / "test_predictions.parquet")
    modeling_results = json.loads((project_root / "reports" / "modeling_results.json").read_text(encoding="utf-8"))["models"]

    print("[INFO] Mengekstrak top fitur TF-IDF per kelas emosi...")
    top_features = extract_top_features(vectorizer, svm_model, top_n=10)

    print("[INFO] Menjalankan Error Analysis pada 37.153 data uji...")
    error_analysis = analyze_errors(pred_df)

    print("[INFO] Menghitung trade-off komputasi skala Big Data...")
    tradeoff_rows = compute_big_data_tradeoff(modeling_results, len(pred_df))

    print("[INFO] Membuat grafik statis (300 DPI) & interaktif (Plotly)...")
    plot_top_tfidf_features(top_features, static_dir)
    plot_error_pairs_comparison(error_analysis, static_dir)
    plot_interactive_tradeoff(tradeoff_rows, interactive_dir)

    summary = {
        "top_tfidf_features_linearsvc": top_features,
        "error_analysis": error_analysis,
        "big_data_tradeoff": tradeoff_rows,
    }
    out_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n=== SELESAI TAHAP 5 (INTERPRETASI & ERROR ANALYSIS) ===")
    print(f"Total error LogReg   : {error_analysis['error_counts']['logreg_errors']:,} / {len(pred_df):,}")
    print(f"Total error LinearSVC: {error_analysis['error_counts']['linearsvc_errors']:,} / {len(pred_df):,}")
    print(f"Total error BiLSTM   : {error_analysis['error_counts']['bilstm_errors']:,} / {len(pred_df):,}")
    print(f"BiLSTM benar saat TF-IDF keduanya salah: {error_analysis['error_counts']['bilstm_right_tfidf_both_wrong']:,} kasus")
    print(f"Ringkasan JSON disimpan ke: {out_json}")


if __name__ == "__main__":
    main()
