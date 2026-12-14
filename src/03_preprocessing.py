"""
Tahap 3: Preprocessing Teks & Feature Engineering
Dataset: dair-ai/emotion (unsplit) -> data bersih tanpa duplikat/konflik label
Pipeline:
  1. Profiling noise teks, pasangan konflik label, dan ukuran vocabulary
  2. Pembersihan teks defensif (lowercasing, regex URL/mention/karakter non-alfabet, normalisasi spasi)
  3. Deduplikasi persis & penghapusan teks dengan label konflik (mencegah label noise & data leakage)
  4. Stratified split 80% train / 10% validation / 10% test
  5. Ekstraksi fitur TF-IDF (unigram + bigram, max_features=25.000, min_df=5, sublinear_tf=True)
"""

import json
import re
from collections import Counter
from pathlib import Path

import joblib
import pandas as pd
from datasets import load_dataset
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split


DATASET_ID = "dair-ai/emotion"
DATASET_CONFIG = "unsplit"
RANDOM_STATE = 42
LABEL_MAP = {
    0: "sadness",
    1: "joy",
    2: "love",
    3: "anger",
    4: "fear",
    5: "surprise",
}

URL_RE = re.compile(r"https?://\S+|www\.\S+")
MENTION_RE = re.compile(r"@\w+")
NON_ALPHA_RE = re.compile(r"[^a-z\s]")
MULTI_SPACE_RE = re.compile(r"\s+")


def clean_text(text: str) -> str:
    """Membersihkan teks media sosial secara defensif."""
    s = str(text).lower()
    s = URL_RE.sub(" ", s)
    s = MENTION_RE.sub(" ", s)
    s = NON_ALPHA_RE.sub(" ", s)
    s = MULTI_SPACE_RE.sub(" ", s).strip()
    return s


def profile_raw_text(df: pd.DataFrame) -> dict:
    """Mengukur noise teks, pasangan konflik label, dan ukuran vocabulary mentah."""
    texts = df["text"].astype(str)
    noise_stats = {
        "has_url": int(texts.str.contains(r"https?://|www\.", regex=True).sum()),
        "has_mention": int(texts.str.contains(r"@\w+", regex=True).sum()),
        "has_hashtag": int(texts.str.contains(r"#\w+", regex=True).sum()),
        "has_digits": int(texts.str.contains(r"\d", regex=True).sum()),
        "has_non_ascii": int(texts.str.contains(r"[^\x00-\x7F]", regex=True).sum()),
        "has_uppercase": int(texts.str.contains(r"[A-Z]", regex=True).sum()),
    }

    grp = df.groupby("text")["label"].agg(list)
    conflicts = grp[grp.apply(lambda x: len(set(x)) > 1)]
    pair_counts: Counter = Counter()
    for labels in conflicts:
        uniq = sorted(set(labels))
        for i in range(len(uniq)):
            for j in range(i + 1, len(uniq)):
                pair_counts[(LABEL_MAP[uniq[i]], LABEL_MAP[uniq[j]])] += 1

    vocab: Counter = Counter()
    for t in texts:
        vocab.update(t.lower().split())

    return {
        "noise_stats": noise_stats,
        "conflict_analysis": {
            "conflicting_unique_texts": int(len(conflicts)),
            "total_rows_in_conflicts": int(conflicts.apply(len).sum()),
            "top_conflict_pairs": [
                {"pair": f"{a} vs {b}", "count": int(cnt)}
                for (a, b), cnt in pair_counts.most_common(10)
            ],
        },
        "vocabulary_stats": {
            "total_unique_tokens": int(len(vocab)),
            "tokens_freq_ge_5": int(sum(1 for c in vocab.values() if c >= 5)),
            "tokens_freq_ge_10": int(sum(1 for c in vocab.values() if c >= 10)),
            "tokens_freq_ge_20": int(sum(1 for c in vocab.values() if c >= 20)),
        },
    }


def main() -> None:
    project_root = Path(__file__).resolve().parent.parent
    raw_path = project_root / "data" / "raw" / "twitter_emotion_unsplit.parquet"
    processed_dir = project_root / "data" / "processed"
    report_path = project_root / "reports" / "preprocessing_summary.json"
    processed_dir.mkdir(parents=True, exist_ok=True)
    report_path.parent.mkdir(parents=True, exist_ok=True)

    print("[INFO] Memuat dataset mentah...")
    if raw_path.exists():
        df = pd.read_parquet(raw_path)
    else:
        df = load_dataset(DATASET_ID, DATASET_CONFIG, split="train").to_pandas()

    raw_rows = len(df)
    print(f"[INFO] Jumlah baris awal: {raw_rows:,}")

    print("[INFO] Menjalankan profiling noise, konflik label, dan vocabulary...")
    raw_profile = profile_raw_text(df)

    # 1. Pembersihan teks
    print("[INFO] Membersihkan teks...")
    df["text_clean"] = df["text"].map(clean_text)
    df = df[df["text_clean"].str.len() > 0].copy()
    after_clean_rows = len(df)

    # 2. Hapus duplikat persis (text_clean + label)
    df = df.drop_duplicates(subset=["text_clean", "label"]).copy()
    after_exact_dedup_rows = len(df)
    exact_dups_removed = after_clean_rows - after_exact_dedup_rows

    # 3. Hapus teks dengan label konflik (muncul di >1 kelas emosi)
    label_nunique = df.groupby("text_clean")["label"].transform("nunique")
    conflict_rows_removed = int((label_nunique > 1).sum())
    df = df[label_nunique == 1].copy()
    df["emotion"] = df["label"].map(LABEL_MAP)
    df = df[["text_clean", "label", "emotion"]].rename(columns={"text_clean": "text"}).reset_index(drop=True)
    clean_rows = len(df)

    print(f"[INFO] Baris setelah hapus duplikat persis : {after_exact_dedup_rows:,} (-{exact_dups_removed:,})")
    print(f"[INFO] Baris setelah hapus label konflik   : {clean_rows:,} (-{conflict_rows_removed:,})")

    # 4. Stratified Split 80% Train / 10% Val / 10% Test
    print("[INFO] Melakukan stratified split (80/10/10)...")
    train_df, temp_df = train_test_split(
        df, test_size=0.20, stratify=df["label"], random_state=RANDOM_STATE
    )
    val_df, test_df = train_test_split(
        temp_df, test_size=0.50, stratify=temp_df["label"], random_state=RANDOM_STATE
    )

    train_df = train_df.reset_index(drop=True)
    val_df = val_df.reset_index(drop=True)
    test_df = test_df.reset_index(drop=True)

    train_df.to_parquet(processed_dir / "train.parquet", index=False)
    val_df.to_parquet(processed_dir / "val.parquet", index=False)
    test_df.to_parquet(processed_dir / "test.parquet", index=False)

    # 5. Ekstraksi Fitur TF-IDF (fit hanya pada train_df untuk mencegah data leakage)
    print("[INFO] Fitting TF-IDF Vectorizer (unigram + bigram, max_features=25000, min_df=5)...")
    vectorizer = TfidfVectorizer(
        ngram_range=(1, 2),
        max_features=25000,
        min_df=5,
        sublinear_tf=True,
    )
    X_train_tfidf = vectorizer.fit_transform(train_df["text"])
    X_val_tfidf = vectorizer.transform(val_df["text"])
    X_test_tfidf = vectorizer.transform(test_df["text"])

    joblib.dump(vectorizer, processed_dir / "tfidf_vectorizer.joblib")
    sparse.save_npz(processed_dir / "X_train_tfidf.npz", X_train_tfidf)
    sparse.save_npz(processed_dir / "X_val_tfidf.npz", X_val_tfidf)
    sparse.save_npz(processed_dir / "X_test_tfidf.npz", X_test_tfidf)

    # Distribusi kelas per split
    def split_dist(sub_df: pd.DataFrame) -> dict:
        vc = sub_df["emotion"].value_counts()
        return {k: int(vc.get(k, 0)) for k in LABEL_MAP.values()}

    summary = {
        "raw_profile": raw_profile,
        "cleaning_pipeline": {
            "raw_rows": int(raw_rows),
            "after_clean_rows": int(after_clean_rows),
            "exact_duplicates_removed": int(exact_dups_removed),
            "conflicting_label_rows_removed": int(conflict_rows_removed),
            "final_clean_unique_rows": int(clean_rows),
            "retention_percentage": round(clean_rows / raw_rows * 100, 2),
        },
        "splits": {
            "random_state": RANDOM_STATE,
            "train_rows": int(len(train_df)),
            "val_rows": int(len(val_df)),
            "test_rows": int(len(test_df)),
            "train_class_distribution": split_dist(train_df),
            "val_class_distribution": split_dist(val_df),
            "test_class_distribution": split_dist(test_df),
        },
        "tfidf_features": {
            "ngram_range": [1, 2],
            "max_features": 25000,
            "min_df": 5,
            "sublinear_tf": True,
            "vocab_size": int(len(vectorizer.vocabulary_)),
            "X_train_shape": list(X_train_tfidf.shape),
            "X_val_shape": list(X_val_tfidf.shape),
            "X_test_shape": list(X_test_tfidf.shape),
            "X_train_nnz": int(X_train_tfidf.nnz),
        },
    }
    report_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n=== SELESAI TAHAP 3 (PREPROCESSING & FEATURE ENGINEERING) ===")
    print(f"Data bersih unik   : {clean_rows:,} ({summary['cleaning_pipeline']['retention_percentage']}%)")
    print(f"Split (80/10/10)   : Train={len(train_df):,} | Val={len(val_df):,} | Test={len(test_df):,}")
    print(f"Matriks TF-IDF     : {X_train_tfidf.shape} (nnz={X_train_tfidf.nnz:,})")
    print(f"Ringkasan JSON     : {report_path}")


if __name__ == "__main__":
    main()
