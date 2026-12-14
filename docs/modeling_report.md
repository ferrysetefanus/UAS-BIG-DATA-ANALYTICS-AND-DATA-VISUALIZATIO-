# Laporan Pemodelan & Perbandingan 3 Model Hybrid — Tahap 4

## 1. Setup Eksperimen
Seluruh model dilatih pada partisi bersih **Train = 297.221**, divalidasi (*hyperparameter tuning* / *checkpointing*) pada **Validation = 37.153**, dan dievaluasi secara seragam pada **Test = 37.153** menggunakan pembobotan kelas seimbang (*class weights*) untuk mengatasi rasio *imbalance* `9,42x`.

| Model | Pendekatan | Hyperparameter Terbaik |
|---|---|---|
| **Logistic Regression** | Machine Learning (TF-IDF 25.000 fitur) | `C = 2.0`, `class_weight = "balanced"` |
| **Linear SVM (`LinearSVC`)** | Machine Learning (TF-IDF 25.000 fitur) | `C = 1.0`, `class_weight = "balanced"` |
| **BiLSTM (PyTorch)** | Deep Learning (Embedding + BiLSTM + Max/Avg Pool) | `vocab = 19.212`, `max_len = 64`, `embed = 64`, `hidden = 64`, `4 epoch` |

---

## 2. Perbandingan Kinerja & Efisiensi Komputasi (Data Uji, n = 37.153)

| Model | Accuracy | Precision (Macro) | Recall (Macro) | Macro F1 | Weighted F1 | Waktu Latih | Waktu Inferensi |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Logistic Regression (TF-IDF)** | 96,64% | 0,9441 | 0,9724 | 0,9575 | 0,9666 | 25,43 dtk | 0,0118 dtk |
| **Linear SVM (TF-IDF)** | 97,21% | 0,9593 | 0,9711 | 0,9651 | 0,9722 | 26,49 dtk | **0,0098 dtk** |
| **BiLSTM (PyTorch)** | **98,88%** | **0,9820** | **0,9897** | **0,9858** | **0,9888** | 1.295,23 dtk | 13,9543 dtk |

---

## 3. Perbandingan F1-Score per Kelas Emosi

| Kelas Emosi | Logistic Regression | Linear SVM | BiLSTM (PyTorch) |
|---|---:|---:|---:|
| `sadness` | 0,9720 | 0,9770 | **0,9922** |
| `joy` | 0,9742 | 0,9777 | **0,9934** |
| `love` | 0,9493 | 0,9616 | **0,9925** |
| `anger` | 0,9591 | 0,9650 | **0,9754** |
| `fear` | 0,9541 | 0,9623 | **0,9822** |
| `surprise` (minoritas) | 0,9366 | 0,9467 | **0,9790** |

---

## 4. Visualisasi & Artefak yang Dihasilkan
- **Grafik Statis 300 DPI**:
  - `reports/figures/static/fig05_model_comparison_metrics.png` — Perbandingan Accuracy, Macro F1, dan Weighted F1.
  - `reports/figures/static/fig06_confusion_matrices.png` — *Normalized Confusion Matrix* untuk ketiga model.
- **Grafik Interaktif Plotly (HTML)**:
  - `reports/figures/interactive/model_comparison_interactive.html` — Perbandingan interaktif metrik klasifikasi dan waktu latih.
- **Prediksi Data Test**: `data/processed/test_predictions.parquet` (digunakan pada Tahap 5 untuk *Error Analysis*).
