# UAS Big Data Analytics & Data Visualization

Proyek Ujian Akhir Semester (UAS) Mata Kuliah **Big Data and Visualization** — Program Studi Magister Teknik Informatika (Dosen: Dr. Tukiyat, M.Si).

- **Topik (Absen 14/32 — Kelompok 2)**: Klasifikasi (*Text Mining / NLP*)
- **Dataset**: [dair-ai/emotion (`unsplit`)](https://huggingface.co/datasets/dair-ai/emotion) — **416.809** tweet berbahasa Inggris dengan 6 kelas emosi (`sadness`, `joy`, `love`, `anger`, `fear`, `surprise`).
- **Rujukan Dataset**: Saravia et al. (EMNLP 2018), *CARER: Contextualized Affect Representations for Emotion Recognition* (`DOI: 10.18653/v1/D18-1404`).

---

## Ringkasan Hasil Eksperimen (Data Uji, `n = 37.153`)

Dari `416.809` tweet mentah, pembersihan dan resolusi konflik label menghasilkan **371.527** tweet unik bersih (retensi `89,14%`), dibagi secara *stratified* 80/10/10 (`297.221` Train / `37.153` Val / `37.153` Test).

| Model | Accuracy | Macro F1 | Weighted F1 | Waktu Latih | Waktu Inferensi | Throughput |
|---|---:|---:|---:|---:|---:|---:|
| **Logistic Regression (TF-IDF)** | 96,64% | 0,9575 | 0,9666 | 25,43 dtk | 0,0118 dtk | 3.148.559 tweet/dtk |
| **Linear SVM (TF-IDF)** | 97,21% | 0,9651 | 0,9722 | 26,49 dtk | **0,0098 dtk** | **3.791.122 tweet/dtk** |
| **BiLSTM (PyTorch)** | **98,88%** | **0,9858** | **0,9888** | 1.295,23 dtk | 13,9543 dtk | 2.663 tweet/dtk |

---

## Struktur Proyek

```text
├── docs/
│   ├── dataset_profile.md                  # Tahap 1: Profil & validasi dataset
│   ├── eda_report.md                       # Tahap 2: Temuan EDA & daftar visualisasi
│   ├── preprocessing_report.md             # Tahap 3: Pipeline preprocessing & TF-IDF
│   ├── modeling_report.md                  # Tahap 4: Hasil evaluasi 3 model hybrid
│   └── interpretation_recommendations.md   # Tahap 5: Error analysis & rekomendasi Big Data
├── notebooks/
│   ├── 01_dataset_validation.ipynb
│   ├── 02_eda_visualization.ipynb
│   ├── 03_preprocessing.ipynb
│   ├── 04_modeling_comparison.ipynb
│   └── 05_interpretation_error_analysis.ipynb
├── paper/
│   ├── paper_jiup_unpam_sinta3.docx              # Draft paper siap submit (.docx) format JIUP UNPAM Sinta 3
│   └── paper_sinta3_klasifikasi_emosi_twitter.md # Draft paper format Markdown
├── reports/
│   ├── figures/
│   │   ├── static/                         # 8 grafik resolusi tinggi 300 DPI (PNG)
│   │   └── interactive/                    # 4 grafik interaktif Plotly (HTML)
│   ├── dataset_profile.json
│   ├── eda_summary.json
│   ├── preprocessing_summary.json
│   ├── modeling_results.json
│   └── interpretation_summary.json
├── src/
│   ├── 01_dataset_validation.py
│   ├── 02_eda_visualization.py
│   ├── 03_preprocessing.py
│   ├── 04_modeling_comparison.py
│   └── 05_interpretation_error_analysis.py
├── requirements.txt
└── README.md
```

---

## Cara Reproduksi Pipeline Lengkap

```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
pip install -r requirements.txt

python src/01_dataset_validation.py
python src/02_eda_visualization.py
python src/03_preprocessing.py
python src/04_modeling_comparison.py
python src/05_interpretation_error_analysis.py
```

## Checklist Pengumpulan UAS (LMS)
- [x] Artikel ilmiah format JIUP UNPAM (Sinta 3): `paper/paper_jiup_unpam_sinta3.docx` (siap dibuka di Microsoft Word & disubmit ke OJS JIUP / LMS).
- [x] Lampiran script program & notebook lengkap: `src/*.py` dan `notebooks/*.ipynb`.
- [x] Visualisasi informatif & interaktif: `reports/figures/static/*.png` dan `reports/figures/interactive/*.html`.
