# UAS Big Data Analytics & Data Visualization

Proyek Ujian Akhir Semester (UAS) Mata Kuliah **Big Data and Visualization** — Program Studi Magister Teknik Informatika.

- **Topik (Absen 14/32 — Kelompok 2)**: Klasifikasi (*Text Mining / NLP*)
- **Dataset**: [dair-ai/emotion (`unsplit`)](https://huggingface.co/datasets/dair-ai/emotion) — 416.809 tweet berbahasa Inggris dengan 6 kelas emosi (`sadness`, `joy`, `love`, `anger`, `fear`, `surprise`).
- **Rujukan Dataset**: Saravia et al. (EMNLP 2018), *CARER: Contextualized Affect Representations for Emotion Recognition* (`DOI: 10.18653/v1/D18-1404`).

## Struktur Proyek

```text
├── docs/
│   └── dataset_profile.md           # Dokumentasi profil & validasi dataset (Tahap 1)
├── notebooks/
│   └── 01_dataset_validation.ipynb  # Notebook validasi dataset (Colab & lokal)
├── reports/
│   └── dataset_profile.json         # Ringkasan metrik validasi dataset (JSON)
├── src/
│   └── 01_dataset_validation.py     # Script Python validasi dataset
├── requirements.txt
└── README.md
```

## Cara Menjalankan (Tahap 1)

```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python src/01_dataset_validation.py
```
