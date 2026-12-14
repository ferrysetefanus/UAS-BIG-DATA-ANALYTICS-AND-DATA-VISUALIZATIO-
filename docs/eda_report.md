# Laporan EDA & Visualisasi — Tahap 2

## 1. Ringkasan Temuan Eksplorasi Data (EDA)

### A. Ketidakseimbangan Kelas (*Class Imbalance*)
- Total data: **416.809** tweet across **6 kelas emosi**.
- Kelas mayoritas: `joy` (**141.067** tweet / **33,84%**) dan `sadness` (**121.187** tweet / **29,07%**).
- Kelas minoritas: `surprise` (**14.972** tweet / **3,59%**) dan `love` (**34.554** tweet / **8,29%**).
- **Rasio Imbalance** (terbesar vs terkecil): **9,42x** (`joy` / `surprise`).
- **Implikasi**: Evaluasi model pada Tahap 4 wajib menggunakan **Macro F1-Score** dan **Weighted F1-Score**, serta mempertimbangkan pembobotan kelas (*class weights*).

### B. Statistik Panjang Teks per Kelas Emosi
| Kelas Emosi | Jumlah Tweet | Mean Kata | Median Kata | P95 Kata | Max Kata | Mean Karakter |
|---|---:|---:|---:|---:|---:|---:|
| `sadness` | 121.187 | 18,49 | 16 | 40 | 101 | 93,13 |
| `joy` | 141.067 | 19,54 | 17 | 41 | 94 | 98,75 |
| `love` | 34.554 | 20,82 | 19 | 43 | 71 | 104,69 |
| `anger` | 57.317 | 19,03 | 17 | 41 | 178 | 96,02 |
| `fear` | 47.712 | 18,96 | 17 | 41 | 79 | 96,69 |
| `surprise` | 14.972 | 19,74 | 18 | 41 | 66 | 99,69 |

- **Implikasi**: 95% tweet di seluruh kelas memiliki panjang $\le 43$ kata. Parameter `max_length = 64` atau `128` token pada model BiLSTM/DistilBERT sudah sangat memadai tanpa kehilangan konteks signifikan.

---

## 2. Daftar Visualisasi yang Dihasilkan

### A. Grafik Statis Resolusi Tinggi (300 DPI — Siap untuk Paper Sinta 3)
1. `reports/figures/static/fig01_class_distribution.png` — Distribusi jumlah dan persentase 6 kelas emosi.
2. `reports/figures/static/fig02_text_length_distribution.png` — Boxplot panjang kata per emosi dan histogram keseluruhan (dengan garis *mean* & *median*).
3. `reports/figures/static/fig03_top_ngrams_per_emotion.png` — Grid 2x3 Top 10 Unigram dominan per kelas emosi.
4. `reports/figures/static/fig04_wordcloud_per_emotion.png` — Grid 2x3 WordCloud per kelas emosi.

### B. Grafik Interaktif Plotly (HTML)
1. `reports/figures/interactive/eda_interactive_class_distribution.html` — Diagram batang interaktif distribusi kelas dengan *hover tooltip*.
2. `reports/figures/interactive/eda_interactive_text_length.html` — Boxplot interaktif panjang kata per kelas (sampel stratifikasi 30.000 tweet).
3. `reports/figures/interactive/eda_interactive_top_ngrams.html` — Diagram batang interaktif Top 12 Unigram & Bigram dengan *dropdown selector* per kelas emosi.
