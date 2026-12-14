"""
Tahap 2: Eksplorasi Data (EDA) & Visualisasi Statis + Interaktif
Dataset: dair-ai/emotion (config: unsplit) - 416.809 tweet, 6 kelas emosi
Output:
  - Grafik statis 300 DPI (PNG) di reports/figures/static/
  - Grafik interaktif Plotly (HTML) di reports/figures/interactive/
  - Ringkasan statistik EDA (JSON) di reports/eda_summary.json
"""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import seaborn as sns
from datasets import load_dataset
from sklearn.feature_extraction.text import CountVectorizer
from wordcloud import WordCloud


DATASET_ID = "dair-ai/emotion"
DATASET_CONFIG = "unsplit"
LABEL_MAP = {
    0: "sadness",
    1: "joy",
    2: "love",
    3: "anger",
    4: "fear",
    5: "surprise",
}
PALETTE = {
    "sadness": "#4C72B0",
    "joy": "#55A868",
    "love": "#DD8452",
    "anger": "#C44E52",
    "fear": "#8172B3",
    "surprise": "#CCB974",
}


def load_data(raw_path: Path) -> pd.DataFrame:
    """Memuat dataset dari cache lokal atau Hugging Face Hub."""
    if raw_path.exists():
        df = pd.read_parquet(raw_path)
    else:
        ds = load_dataset(DATASET_ID, DATASET_CONFIG, split="train")
        df = ds.to_pandas()
    df["emotion"] = df["label"].map(LABEL_MAP)
    df["char_len"] = df["text"].astype(str).str.len()
    df["word_len"] = df["text"].astype(str).str.split().str.len()
    return df


def compute_top_ngrams(
    texts: pd.Series, ngram_range: tuple[int, int], top_n: int = 12
) -> list[dict]:
    """Menghitung top N-gram paling sering muncul (mengabaikan English stopwords)."""
    vec = CountVectorizer(
        stop_words="english",
        ngram_range=ngram_range,
        max_features=5000,
    )
    matrix = vec.fit_transform(texts.astype(str))
    counts = np.asarray(matrix.sum(axis=0)).ravel()
    vocab = np.asarray(vec.get_feature_names_out())
    top_idx = counts.argsort()[::-1][:top_n]
    return [
        {"term": str(vocab[i]), "count": int(counts[i])}
        for i in top_idx
    ]


def plot_static_class_distribution(dist_df: pd.DataFrame, out_dir: Path) -> None:
    """Grafik statis 300 DPI: distribusi kelas emosi."""
    sns.set_theme(style="whitegrid")
    fig, ax = plt.subplots(figsize=(9, 5))
    colors = [PALETTE[e] for e in dist_df["emotion"]]
    bars = ax.bar(dist_df["emotion"], dist_df["count"], color=colors, edgecolor="#222222", linewidth=0.6)

    for bar, (_, row) in zip(bars, dist_df.iterrows()):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 2500,
            f"{row['count']:,}\n({row['percentage']:.2f}%)",
            ha="center",
            va="bottom",
            fontsize=9,
            fontweight="bold",
        )

    ax.set_title("Distribusi Kelas Emosi Dataset Twitter Emotion (n = 416.809)", fontsize=13, fontweight="bold", pad=14)
    ax.set_xlabel("Kelas Emosi", fontsize=11)
    ax.set_ylabel("Jumlah Tweet", fontsize=11)
    ax.set_ylim(0, dist_df["count"].max() * 1.18)
    plt.tight_layout()
    fig.savefig(out_dir / "fig01_class_distribution.png", dpi=300)
    plt.close(fig)


def plot_static_text_length(df: pd.DataFrame, out_dir: Path) -> None:
    """Grafik statis 300 DPI: distribusi panjang kata dan karakter per emosi."""
    sns.set_theme(style="whitegrid")
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    order = list(LABEL_MAP.values())
    sns.boxplot(
        data=df,
        x="emotion",
        y="word_len",
        hue="emotion",
        order=order,
        palette=PALETTE,
        legend=False,
        showfliers=False,
        ax=axes[0],
    )
    axes[0].set_title("Distribusi Jumlah Kata per Kelas Emosi (Tanpa Outlier)", fontsize=11, fontweight="bold")
    axes[0].set_xlabel("Kelas Emosi")
    axes[0].set_ylabel("Jumlah Kata")

    sns.histplot(df["word_len"], bins=50, kde=True, color="#4C72B0", ax=axes[1])
    axes[1].axvline(df["word_len"].median(), color="#C44E52", linestyle="--", linewidth=1.5, label=f"Median = {df['word_len'].median():.0f}")
    axes[1].axvline(df["word_len"].mean(), color="#55A868", linestyle="-.", linewidth=1.5, label=f"Mean = {df['word_len'].mean():.2f}")
    axes[1].set_title("Histogram Panjang Kata Keseluruhan", fontsize=11, fontweight="bold")
    axes[1].set_xlabel("Jumlah Kata")
    axes[1].set_ylabel("Frekuensi")
    axes[1].legend()

    plt.tight_layout()
    fig.savefig(out_dir / "fig02_text_length_distribution.png", dpi=300)
    plt.close(fig)


def plot_static_top_ngrams(ngrams_by_emotion: dict, out_dir: Path) -> None:
    """Grafik statis 300 DPI: 2x3 grid top 10 unigram per kelas emosi."""
    sns.set_theme(style="whitegrid")
    fig, axes = plt.subplots(2, 3, figsize=(15, 9))
    axes = axes.ravel()

    for ax, (emotion, items) in zip(axes, ngrams_by_emotion.items()):
        top10 = items["unigrams"][:10][::-1]
        terms = [x["term"] for x in top10]
        counts = [x["count"] for x in top10]
        ax.barh(terms, counts, color=PALETTE[emotion], edgecolor="#222222", linewidth=0.4)
        ax.set_title(f"Top 10 Unigram: {emotion.capitalize()}", fontsize=11, fontweight="bold")
        ax.set_xlabel("Frekuensi")

    fig.suptitle("Kata Dominan (Unigram) per Kelas Emosi", fontsize=14, fontweight="bold", y=1.01)
    plt.tight_layout()
    fig.savefig(out_dir / "fig03_top_ngrams_per_emotion.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_static_wordclouds(df: pd.DataFrame, out_dir: Path) -> None:
    """Grafik statis 300 DPI: 2x3 grid WordCloud per kelas emosi."""
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    axes = axes.ravel()

    for ax, emotion in zip(axes, LABEL_MAP.values()):
        subset = df.loc[df["emotion"] == emotion, "text"]
        if len(subset) > 40000:
            subset = subset.sample(40000, random_state=42)
        joined_text = " ".join(subset.astype(str).tolist())
        wc = WordCloud(
            width=800,
            height=450,
            background_color="white",
            max_words=100,
            random_state=42,
        ).generate(joined_text)
        ax.imshow(wc, interpolation="bilinear")
        ax.set_title(f"WordCloud: {emotion.capitalize()}", fontsize=11, fontweight="bold")
        ax.axis("off")

    fig.suptitle("WordCloud per Kelas Emosi (Twitter Emotion)", fontsize=14, fontweight="bold", y=1.01)
    plt.tight_layout()
    fig.savefig(out_dir / "fig04_wordcloud_per_emotion.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_interactive_charts(
    df: pd.DataFrame,
    dist_df: pd.DataFrame,
    ngrams_by_emotion: dict,
    out_dir: Path,
) -> None:
    """Membuat 3 grafik interaktif Plotly dalam format HTML."""
    # 1. Interactive Class Distribution
    fig_dist = px.bar(
        dist_df,
        x="emotion",
        y="count",
        color="emotion",
        color_discrete_map=PALETTE,
        text="percentage",
        hover_data={"label": True, "count": ":,", "percentage": ":.2f"},
        title="Distribusi Interaktif Kelas Emosi (dair-ai/emotion, n = 416.809)",
    )
    fig_dist.update_traces(texttemplate="%{text:.2f}%", textposition="outside")
    fig_dist.update_layout(xaxis_title="Kelas Emosi", yaxis_title="Jumlah Tweet", showlegend=False)
    fig_dist.write_html(out_dir / "eda_interactive_class_distribution.html", include_plotlyjs="cdn")

    # 2. Interactive Text Length (sampled 30k stratified for smooth browser rendering)
    sample_df = pd.concat(
        [
            df[df["emotion"] == emo].sample(
                min(int((df["emotion"] == emo).sum()), 5000), random_state=42
            )
            for emo in LABEL_MAP.values()
        ],
        ignore_index=True,
    )
    fig_len = px.box(
        sample_df,
        x="emotion",
        y="word_len",
        color="emotion",
        color_discrete_map=PALETTE,
        category_orders={"emotion": list(LABEL_MAP.values())},
        title="Distribusi Interaktif Panjang Kata per Kelas Emosi (Sampel Stratifikasi 30.000 Tweet)",
    )
    fig_len.update_layout(xaxis_title="Kelas Emosi", yaxis_title="Jumlah Kata", showlegend=False)
    fig_len.write_html(out_dir / "eda_interactive_text_length.html", include_plotlyjs="cdn")

    # 3. Interactive Top Unigrams & Bigrams Dropdown
    fig_ng = go.Figure()
    emotions = list(LABEL_MAP.values())
    buttons = []
    trace_idx = 0

    for i, emotion in enumerate(emotions):
        for gram_type, label_txt in [("unigrams", "Unigram"), ("bigrams", "Bigram")]:
            items = ngrams_by_emotion[emotion][gram_type][:12][::-1]
            visible = i == 0 and gram_type == "unigrams"
            fig_ng.add_trace(
                go.Bar(
                    x=[x["count"] for x in items],
                    y=[x["term"] for x in items],
                    orientation="h",
                    marker_color=PALETTE[emotion],
                    name=f"{emotion} ({label_txt})",
                    visible=visible,
                )
            )
            trace_idx += 1

    total_traces = trace_idx
    idx = 0
    for emotion in emotions:
        for gram_type, label_txt in [("unigrams", "Unigram"), ("bigrams", "Bigram")]:
            vis_mask = [False] * total_traces
            vis_mask[idx] = True
            buttons.append(
                dict(
                    label=f"{emotion.capitalize()} - {label_txt}",
                    method="update",
                    args=[
                        {"visible": vis_mask},
                        {"title": f"Top 12 {label_txt} pada Kelas {emotion.capitalize()}"},
                    ],
                )
            )
            idx += 1

    fig_ng.update_layout(
        title="Top 12 Unigram pada Kelas Sadness",
        xaxis_title="Frekuensi",
        yaxis_title="Term",
        updatemenus=[dict(active=0, buttons=buttons, x=1.02, y=1.0, xanchor="left")],
        margin=dict(r=220),
    )
    fig_ng.write_html(out_dir / "eda_interactive_top_ngrams.html", include_plotlyjs="cdn")


def main() -> None:
    project_root = Path(__file__).resolve().parent.parent
    raw_path = project_root / "data" / "raw" / "twitter_emotion_unsplit.parquet"
    static_dir = project_root / "reports" / "figures" / "static"
    interactive_dir = project_root / "reports" / "figures" / "interactive"
    summary_path = project_root / "reports" / "eda_summary.json"

    static_dir.mkdir(parents=True, exist_ok=True)
    interactive_dir.mkdir(parents=True, exist_ok=True)

    print("[INFO] Memuat dataset...")
    df = load_data(raw_path)

    # 1. Distribusi kelas
    dist_df = (
        df.groupby(["label", "emotion"])
        .size()
        .reset_index(name="count")
        .sort_values("label")
    )
    dist_df["percentage"] = (dist_df["count"] / len(df) * 100).round(4)
    imbalance_ratio = round(float(dist_df["count"].max() / dist_df["count"].min()), 2)

    # 2. Statistik panjang teks per kelas
    length_stats = []
    for emotion in LABEL_MAP.values():
        sub = df[df["emotion"] == emotion]
        length_stats.append(
            {
                "emotion": emotion,
                "count": int(len(sub)),
                "word_mean": round(float(sub["word_len"].mean()), 2),
                "word_median": float(sub["word_len"].median()),
                "word_p95": float(sub["word_len"].quantile(0.95)),
                "word_max": int(sub["word_len"].max()),
                "char_mean": round(float(sub["char_len"].mean()), 2),
                "char_median": float(sub["char_len"].median()),
            }
        )

    # 3. Top unigrams & bigrams per kelas
    print("[INFO] Menghitung top unigrams dan bigrams per kelas...")
    ngrams_by_emotion = {}
    for emotion in LABEL_MAP.values():
        texts = df.loc[df["emotion"] == emotion, "text"]
        ngrams_by_emotion[emotion] = {
            "unigrams": compute_top_ngrams(texts, (1, 1), top_n=12),
            "bigrams": compute_top_ngrams(texts, (2, 2), top_n=12),
        }

    # 4. Generate visualisasi statis & interaktif
    print("[INFO] Membuat grafik statis (300 DPI)...")
    plot_static_class_distribution(dist_df, static_dir)
    plot_static_text_length(df, static_dir)
    plot_static_top_ngrams(ngrams_by_emotion, static_dir)
    plot_static_wordclouds(df, static_dir)

    print("[INFO] Membuat grafik interaktif Plotly (HTML)...")
    plot_interactive_charts(df, dist_df, ngrams_by_emotion, interactive_dir)

    # 5. Simpan ringkasan EDA JSON
    eda_summary = {
        "total_rows": int(len(df)),
        "imbalance_ratio_max_to_min": imbalance_ratio,
        "class_distribution": dist_df.to_dict(orient="records"),
        "length_stats_per_emotion": length_stats,
        "top_ngrams_per_emotion": ngrams_by_emotion,
    }
    summary_path.write_text(json.dumps(eda_summary, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n=== SELESAI TAHAP 2 (EDA & VISUALISASI) ===")
    print(f"Rasio imbalance (joy / surprise): {imbalance_ratio}x")
    print(f"Grafik statis (PNG 300 DPI)     : {static_dir}")
    print(f"Grafik interaktif (HTML)        : {interactive_dir}")
    print(f"Ringkasan EDA JSON              : {summary_path}")


if __name__ == "__main__":
    main()
