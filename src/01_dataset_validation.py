"""
Tahap 1: Pengumpulan & Validasi Dataset Publik Skala Besar
Dataset: dair-ai/emotion (config: unsplit) - Twitter Emotion Recognition (CARER)
Sumber: https://huggingface.co/datasets/dair-ai/emotion
Paper: Saravia et al. (EMNLP 2018), "CARER: Contextualized Affect Representations for Emotion Recognition"
"""

import json
from pathlib import Path
import pandas as pd
from datasets import load_dataset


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


def load_or_fetch_dataset(raw_path: Path) -> pd.DataFrame:
    """Memuat dataset dari cache lokal jika ada, atau mengunduh dari Hugging Face Hub."""
    if raw_path.exists():
        print(f"[INFO] Memuat dataset dari cache lokal: {raw_path}")
        return pd.read_parquet(raw_path)

    print(f"[INFO] Mengunduh dataset '{DATASET_ID}' (config='{DATASET_CONFIG}') dari Hugging Face Hub...")
    ds = load_dataset(DATASET_ID, DATASET_CONFIG, split="train")
    df = ds.to_pandas()

    raw_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(raw_path, index=False)
    print(f"[INFO] Dataset disimpan ke cache lokal: {raw_path}")
    return df


def validate_dataset(df: pd.DataFrame) -> dict:
    """Melakukan validasi dimensi, tipe data, missing values, duplikat, dan distribusi kelas."""
    n_rows, n_cols = df.shape
    memory_mb = float(df.memory_usage(deep=True).sum() / (1024 ** 2))
    dtypes = {col: str(dtype) for col, dtype in df.dtypes.items()}

    # Pengecekan missing values dan string kosong
    null_counts = {col: int(df[col].isna().sum()) for col in df.columns}
    empty_text_count = int((df["text"].astype(str).str.strip() == "").sum())

    # Pengecekan duplikat
    exact_duplicates = int(df.duplicated().sum())
    text_duplicates = int(df.duplicated(subset=["text"]).sum())
    conflicting_label_texts = int(
        df.groupby("text")["label"].nunique().gt(1).sum()
    )

    # Distribusi kelas
    label_counts = df["label"].value_counts().sort_index()
    class_distribution = []
    for label_id, count in label_counts.items():
        label_name = LABEL_MAP.get(int(label_id), f"unknown_{label_id}")
        pct = round(float(count) / n_rows * 100, 4)
        class_distribution.append(
            {
                "label_id": int(label_id),
                "label_name": label_name,
                "count": int(count),
                "percentage": pct,
            }
        )

    # Statistik panjang teks dasar
    char_lengths = df["text"].astype(str).str.len()
    word_counts = df["text"].astype(str).str.split().str.len()

    summary = {
        "dataset_id": DATASET_ID,
        "dataset_config": DATASET_CONFIG,
        "source_url": "https://huggingface.co/datasets/dair-ai/emotion",
        "paper_reference": (
            "Saravia, E., Liu, H.-C. T., Huang, Y.-H., Wu, J., & Chen, Y.-S. (2018). "
            "CARER: Contextualized Affect Representations for Emotion Recognition. "
            "Proceedings of the 2018 Conference on Empirical Methods in Natural Language Processing (EMNLP), 3687-3697. "
            "DOI: 10.18653/v1/D18-1404"
        ),
        "dimensions": {"rows": int(n_rows), "columns": int(n_cols)},
        "memory_usage_mb": round(memory_mb, 2),
        "dtypes": dtypes,
        "missing_values": null_counts,
        "empty_or_whitespace_texts": empty_text_count,
        "duplicates": {
            "exact_row_duplicates": exact_duplicates,
            "duplicate_texts": text_duplicates,
            "conflicting_label_texts": conflicting_label_texts,
        },
        "text_length_summary": {
            "char_min": int(char_lengths.min()),
            "char_median": float(char_lengths.median()),
            "char_mean": round(float(char_lengths.mean()), 2),
            "char_max": int(char_lengths.max()),
            "word_min": int(word_counts.min()),
            "word_median": float(word_counts.median()),
            "word_mean": round(float(word_counts.mean()), 2),
            "word_max": int(word_counts.max()),
        },
        "class_distribution": class_distribution,
    }
    return summary


def main() -> None:
    project_root = Path(__file__).resolve().parent.parent
    raw_path = project_root / "data" / "raw" / "twitter_emotion_unsplit.parquet"
    report_path = project_root / "reports" / "dataset_profile.json"

    df = load_or_fetch_dataset(raw_path)
    summary = validate_dataset(df)

    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n=== HASIL VALIDASI DATASET ===")
    print(f"Dataset       : {summary['dataset_id']} ({summary['dataset_config']})")
    print(f"Dimensi       : {summary['dimensions']['rows']:,} baris x {summary['dimensions']['columns']} kolom")
    print(f"Memori (RAM)  : {summary['memory_usage_mb']} MB")
    print(f"Tipe Data     : {summary['dtypes']}")
    print(f"Missing Values: {summary['missing_values']} (Teks kosong: {summary['empty_or_whitespace_texts']})")
    print(f"Duplikat      : {summary['duplicates']}")
    print("\nDistribusi Kelas:")
    for item in summary["class_distribution"]:
        print(f"  - {item['label_id']} ({item['label_name']:<8}): {item['count']:>7,} ({item['percentage']:>6.2f}%)")
    print(f"\n[INFO] Ringkasan JSON disimpan ke: {report_path}")


if __name__ == "__main__":
    main()
