"""
Tahap 4: Implementasi & Perbandingan 3 Model Hybrid (ML Klasik vs Deep Learning)
Model yang dibandingkan:
  1. Logistic Regression (TF-IDF + class_weight='balanced')
  2. Linear SVM / LinearSVC (TF-IDF + class_weight='balanced')
  3. Bidirectional LSTM (PyTorch Embedding + BiLSTM + Max/Avg Pooling + Class Weights)

Output:
  - Ringkasan metrik & confusion matrix: reports/modeling_results.json
  - Prediksi data test (untuk Tahap 5 Error Analysis): data/processed/test_predictions.parquet
  - Grafik statis 300 DPI: reports/figures/static/fig05_model_comparison_metrics.png & fig06_confusion_matrices.png
  - Grafik interaktif Plotly: reports/figures/interactive/model_comparison_interactive.html
"""

import json
import time
from collections import Counter
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import seaborn as sns
import torch
import torch.nn as nn
from scipy import sparse
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.svm import LinearSVC
from sklearn.utils.class_weight import compute_class_weight
from torch.utils.data import DataLoader, TensorDataset


RANDOM_STATE = 42
LABEL_NAMES = ["sadness", "joy", "love", "anger", "fear", "surprise"]
NUM_CLASSES = len(LABEL_NAMES)


def evaluate_predictions(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """Menghitung metrik evaluasi standar multiclass."""
    report = classification_report(
        y_true, y_pred, target_names=LABEL_NAMES, output_dict=True, zero_division=0
    )
    cm = confusion_matrix(y_true, y_pred)
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision_macro": round(float(precision_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "recall_macro": round(float(recall_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "f1_macro": round(float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "f1_weighted": round(float(f1_score(y_true, y_pred, average="weighted", zero_division=0)), 4),
        "per_class_f1": {name: round(float(report[name]["f1-score"]), 4) for name in LABEL_NAMES},
        "confusion_matrix": cm.tolist(),
    }


def train_logistic_regression(
    X_train, y_train, X_val, y_val, X_test, y_test
) -> tuple[dict, np.ndarray, LogisticRegression]:
    """Tuning C pada Val, lalu latih dan evaluasi Logistic Regression."""
    best_c, best_val_f1, best_model = 1.0, -1.0, None
    t0 = time.perf_counter()
    for c_val in [0.5, 1.0, 2.0]:
        clf = LogisticRegression(
            C=c_val,
            class_weight="balanced",
            max_iter=500,
            random_state=RANDOM_STATE,
        )
        clf.fit(X_train, y_train)
        val_pred = clf.predict(X_val)
        val_f1 = f1_score(y_val, val_pred, average="macro")
        print(f"  [LogReg] C={c_val} -> Val Macro-F1: {val_f1:.4f}")
        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            best_c = c_val
            best_model = clf

    # Refit final timing with best C
    t_fit_start = time.perf_counter()
    final_clf = LogisticRegression(
        C=best_c,
        class_weight="balanced",
        max_iter=500,
        random_state=RANDOM_STATE,
    )
    final_clf.fit(X_train, y_train)
    train_time = time.perf_counter() - t_fit_start

    t_inf_start = time.perf_counter()
    y_test_pred = final_clf.predict(X_test)
    inf_time = time.perf_counter() - t_inf_start

    metrics = evaluate_predictions(y_test, y_test_pred)
    metrics.update(
        {
            "model_name": "Logistic Regression (TF-IDF)",
            "best_params": {"C": best_c, "class_weight": "balanced"},
            "val_f1_macro": round(float(best_val_f1), 4),
            "train_time_sec": round(float(train_time), 2),
            "total_tuning_time_sec": round(float(time.perf_counter() - t0), 2),
            "inference_time_sec": round(float(inf_time), 4),
        }
    )
    return metrics, y_test_pred, final_clf


def train_linear_svc(
    X_train, y_train, X_val, y_val, X_test, y_test
) -> tuple[dict, np.ndarray, LinearSVC]:
    """Tuning C pada Val, lalu latih dan evaluasi LinearSVC."""
    best_c, best_val_f1 = 0.5, -1.0
    t0 = time.perf_counter()
    for c_val in [0.1, 0.5, 1.0]:
        clf = LinearSVC(
            C=c_val,
            class_weight="balanced",
            random_state=RANDOM_STATE,
        )
        clf.fit(X_train, y_train)
        val_pred = clf.predict(X_val)
        val_f1 = f1_score(y_val, val_pred, average="macro")
        print(f"  [LinearSVC] C={c_val} -> Val Macro-F1: {val_f1:.4f}")
        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            best_c = c_val

    t_fit_start = time.perf_counter()
    final_clf = LinearSVC(
        C=best_c,
        class_weight="balanced",
        random_state=RANDOM_STATE,
    )
    final_clf.fit(X_train, y_train)
    train_time = time.perf_counter() - t_fit_start

    t_inf_start = time.perf_counter()
    y_test_pred = final_clf.predict(X_test)
    inf_time = time.perf_counter() - t_inf_start

    metrics = evaluate_predictions(y_test, y_test_pred)
    metrics.update(
        {
            "model_name": "Linear SVM (TF-IDF)",
            "best_params": {"C": best_c, "class_weight": "balanced"},
            "val_f1_macro": round(float(best_val_f1), 4),
            "train_time_sec": round(float(train_time), 2),
            "total_tuning_time_sec": round(float(time.perf_counter() - t0), 2),
            "inference_time_sec": round(float(inf_time), 4),
        }
    )
    return metrics, y_test_pred, final_clf


class BiLSTMClassifier(nn.Module):
    """Arsitektur Bidirectional LSTM dengan Global Max + Mean Pooling."""

    def __init__(self, vocab_size: int, embed_dim: int = 64, hidden_dim: int = 64, num_classes: int = 6):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.dropout = nn.Dropout(0.3)
        self.lstm = nn.LSTM(
            embed_dim,
            hidden_dim,
            batch_first=True,
            bidirectional=True,
        )
        self.fc = nn.Linear(hidden_dim * 4, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        emb = self.dropout(self.embedding(x))
        out, _ = self.lstm(emb)
        avg_pool = out.mean(dim=1)
        max_pool, _ = out.max(dim=1)
        feat = self.dropout(torch.cat([avg_pool, max_pool], dim=1))
        return self.fc(feat)


def build_vocab(texts: pd.Series, max_vocab: int = 25000, min_freq: int = 5) -> dict[str, int]:
    """Membangun vocabulary dari data latih saja."""
    counter: Counter = Counter()
    for text in texts:
        counter.update(str(text).split())
    vocab = {"<PAD>": 0, "<UNK>": 1}
    for word, freq in counter.most_common(max_vocab - 2):
        if freq >= min_freq:
            vocab[word] = len(vocab)
    return vocab


def encode_texts(texts: pd.Series, vocab: dict[str, int], max_len: int = 64) -> torch.Tensor:
    """Mengubah daftar kalimat menjadi tensor integer ber-padding."""
    arr = np.zeros((len(texts), max_len), dtype=np.int64)
    unk_idx = vocab["<UNK>"]
    for i, text in enumerate(texts):
        tokens = str(text).split()[:max_len]
        for j, tok in enumerate(tokens):
            arr[i, j] = vocab.get(tok, unk_idx)
    return torch.from_numpy(arr)


def train_bilstm(
    train_df: pd.DataFrame, val_df: pd.DataFrame, test_df: pd.DataFrame
) -> tuple[dict, np.ndarray]:
    """Melatih dan mengevaluasi PyTorch BiLSTM."""
    torch.manual_seed(RANDOM_STATE)
    np.random.seed(RANDOM_STATE)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    vocab = build_vocab(train_df["text"], max_vocab=25000, min_freq=5)
    max_len = 64

    X_train_seq = encode_texts(train_df["text"], vocab, max_len)
    y_train_t = torch.tensor(train_df["label"].values, dtype=torch.long)
    X_val_seq = encode_texts(val_df["text"], vocab, max_len)
    y_val_np = val_df["label"].values
    X_test_seq = encode_texts(test_df["text"], vocab, max_len)
    y_test_np = test_df["label"].values

    train_loader = DataLoader(TensorDataset(X_train_seq, y_train_t), batch_size=512, shuffle=True)
    val_loader = DataLoader(TensorDataset(X_val_seq), batch_size=1024, shuffle=False)
    test_loader = DataLoader(TensorDataset(X_test_seq), batch_size=1024, shuffle=False)

    weights = compute_class_weight("balanced", classes=np.arange(NUM_CLASSES), y=train_df["label"].values)
    class_weights_t = torch.tensor(weights, dtype=torch.float32, device=device)

    model = BiLSTMClassifier(vocab_size=len(vocab), embed_dim=64, hidden_dim=64, num_classes=NUM_CLASSES).to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights_t)
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)

    epochs = 4
    best_val_f1 = -1.0
    best_state = None
    t_train_start = time.perf_counter()

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        for bx, by in train_loader:
            bx, by = bx.to(device), by.to(device)
            optimizer.zero_grad()
            logits = model(bx)
            loss = criterion(logits, by)
            loss.backward()
            optimizer.step()
            total_loss += float(loss.item()) * len(bx)

        model.eval()
        val_preds = []
        with torch.no_grad():
            for (bx,) in val_loader:
                logits = model(bx.to(device))
                val_preds.append(logits.argmax(dim=1).cpu().numpy())
        val_pred_np = np.concatenate(val_preds)
        val_f1 = f1_score(y_val_np, val_pred_np, average="macro")
        avg_loss = total_loss / len(train_df)
        print(f"  [BiLSTM] Epoch {epoch}/{epochs} | Loss: {avg_loss:.4f} | Val Macro-F1: {val_f1:.4f}")
        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    train_time = time.perf_counter() - t_train_start
    if best_state is not None:
        model.load_state_dict(best_state)

    model.eval()
    t_inf_start = time.perf_counter()
    test_preds = []
    with torch.no_grad():
        for (bx,) in test_loader:
            logits = model(bx.to(device))
            test_preds.append(logits.argmax(dim=1).cpu().numpy())
    y_test_pred = np.concatenate(test_preds)
    inf_time = time.perf_counter() - t_inf_start

    metrics = evaluate_predictions(y_test_np, y_test_pred)
    metrics.update(
        {
            "model_name": "BiLSTM (PyTorch)",
            "best_params": {
                "vocab_size": len(vocab),
                "max_len": max_len,
                "embed_dim": 64,
                "hidden_dim": 64,
                "epochs": epochs,
                "batch_size": 512,
                "device": str(device),
            },
            "val_f1_macro": round(float(best_val_f1), 4),
            "train_time_sec": round(float(train_time), 2),
            "total_tuning_time_sec": round(float(train_time), 2),
            "inference_time_sec": round(float(inf_time), 4),
        }
    )
    return metrics, y_test_pred


def plot_model_comparison(results: list[dict], static_dir: Path, interactive_dir: Path) -> None:
    """Membuat grafik perbandingan metrik statis (300 DPI) dan interaktif (Plotly)."""
    sns.set_theme(style="whitegrid")
    df_res = pd.DataFrame(results)

    # 1. Static Grouped Bar Chart (300 DPI)
    metrics_cols = ["accuracy", "f1_macro", "f1_weighted"]
    labels_pretty = ["Accuracy", "Macro F1-Score", "Weighted F1-Score"]
    x = np.arange(len(df_res))
    width = 0.25

    fig, ax = plt.subplots(figsize=(10, 5.5))
    colors = ["#4C72B0", "#55A868", "#DD8452"]
    for i, (col, label, color) in enumerate(zip(metrics_cols, labels_pretty, colors)):
        vals = df_res[col].values * 100
        bars = ax.bar(x + (i - 1) * width, vals, width, label=label, color=color, edgecolor="#222222", linewidth=0.5)
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, v + 0.4, f"{v:.2f}%", ha="center", va="bottom", fontsize=8.5, fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels(df_res["model_name"], fontsize=10, fontweight="bold")
    ax.set_ylim(75, 100)
    ax.set_ylabel("Skor (%)", fontsize=11)
    ax.set_title("Perbandingan Kinerja 3 Model Klasifikasi Emosi pada Data Uji (n = 37.153)", fontsize=12.5, fontweight="bold", pad=12)
    ax.legend(loc="lower right")
    plt.tight_layout()
    fig.savefig(static_dir / "fig05_model_comparison_metrics.png", dpi=300)
    plt.close(fig)

    # 2. Static Normalized Confusion Matrices (300 DPI)
    fig, axes = plt.subplots(1, 3, figsize=(18, 5.5))
    for ax, res in zip(axes, results):
        cm = np.array(res["confusion_matrix"], dtype=float)
        cm_norm = cm / cm.sum(axis=1, keepdims=True)
        sns.heatmap(
            cm_norm,
            annot=True,
            fmt=".2f",
            cmap="Blues",
            xticklabels=LABEL_NAMES,
            yticklabels=LABEL_NAMES,
            cbar=False,
            ax=ax,
        )
        ax.set_title(f"{res['model_name']}\n(Macro F1: {res['f1_macro']:.4f})", fontsize=11, fontweight="bold")
        ax.set_xlabel("Prediksi")
        ax.set_ylabel("Aktual")

    plt.tight_layout()
    fig.savefig(static_dir / "fig06_confusion_matrices.png", dpi=300)
    plt.close(fig)

    # 3. Interactive Plotly Comparison (Metrics + Latency)
    fig_p = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=("Metrik Klasifikasi (%)", "Waktu Latih (Detik)"),
    )
    for col, label, color in zip(metrics_cols, labels_pretty, colors):
        fig_p.add_trace(
            go.Bar(name=label, x=df_res["model_name"], y=(df_res[col] * 100).round(2), marker_color=color),
            row=1,
            col=1,
        )
    fig_p.add_trace(
        go.Bar(name="Train Time (s)", x=df_res["model_name"], y=df_res["train_time_sec"], marker_color="#C44E52", showlegend=False),
        row=1,
        col=2,
    )
    fig_p.update_layout(
        title="Perbandingan Interaktif Performa & Efisiensi Komputasi 3 Model",
        barmode="group",
        height=480,
    )
    fig_p.write_html(interactive_dir / "model_comparison_interactive.html", include_plotlyjs="cdn")


def main() -> None:
    project_root = Path(__file__).resolve().parent.parent
    processed_dir = project_root / "data" / "processed"
    models_dir = project_root / "models"
    static_dir = project_root / "reports" / "figures" / "static"
    interactive_dir = project_root / "reports" / "figures" / "interactive"
    report_path = project_root / "reports" / "modeling_results.json"

    models_dir.mkdir(parents=True, exist_ok=True)
    static_dir.mkdir(parents=True, exist_ok=True)
    interactive_dir.mkdir(parents=True, exist_ok=True)

    print("[INFO] Memuat partisi data dan matriks TF-IDF...")
    train_df = pd.read_parquet(processed_dir / "train.parquet")
    val_df = pd.read_parquet(processed_dir / "val.parquet")
    test_df = pd.read_parquet(processed_dir / "test.parquet")

    X_train_tfidf = sparse.load_npz(processed_dir / "X_train_tfidf.npz")
    X_val_tfidf = sparse.load_npz(processed_dir / "X_val_tfidf.npz")
    X_test_tfidf = sparse.load_npz(processed_dir / "X_test_tfidf.npz")

    y_train = train_df["label"].values
    y_val = val_df["label"].values
    y_test = test_df["label"].values

    print("\n[MODEL 1] Logistic Regression (TF-IDF)...")
    lr_metrics, lr_pred, lr_model = train_logistic_regression(
        X_train_tfidf, y_train, X_val_tfidf, y_val, X_test_tfidf, y_test
    )
    joblib.dump(lr_model, models_dir / "logistic_regression.joblib")

    print("\n[MODEL 2] Linear SVM (TF-IDF)...")
    svm_metrics, svm_pred, svm_model = train_linear_svc(
        X_train_tfidf, y_train, X_val_tfidf, y_val, X_test_tfidf, y_test
    )
    joblib.dump(svm_model, models_dir / "linear_svc.joblib")

    print("\n[MODEL 3] BiLSTM (PyTorch)...")
    bilstm_metrics, bilstm_pred = train_bilstm(train_df, val_df, test_df)

    results = [lr_metrics, svm_metrics, bilstm_metrics]
    report_path.write_text(json.dumps({"models": results}, indent=2, ensure_ascii=False), encoding="utf-8")

    # Simpan prediksi test untuk Tahap 5 (Error Analysis)
    pred_df = test_df.copy()
    pred_df["pred_logreg"] = lr_pred
    pred_df["pred_linearsvc"] = svm_pred
    pred_df["pred_bilstm"] = bilstm_pred
    pred_df.to_parquet(processed_dir / "test_predictions.parquet", index=False)

    print("\n[INFO] Membuat grafik perbandingan model & confusion matrix...")
    plot_model_comparison(results, static_dir, interactive_dir)

    print("\n=== RINGKASAN HASIL PERBANDINGAN 3 MODEL ===")
    for r in results:
        print(
            f"- {r['model_name']:<30} | Acc: {r['accuracy']:.4f} | Macro-F1: {r['f1_macro']:.4f} "
            f"| Weighted-F1: {r['f1_weighted']:.4f} | Train: {r['train_time_sec']}s | Inf: {r['inference_time_sec']}s"
        )
    print(f"\n[INFO] Laporan JSON disimpan ke: {report_path}")


if __name__ == "__main__":
    main()
