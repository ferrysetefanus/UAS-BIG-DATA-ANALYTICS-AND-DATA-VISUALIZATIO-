# Interpretasi Hasil, Error Analysis & Rekomendasi — Tahap 5

## 1. Interpretasi Fitur Dominan (Linear SVM TF-IDF)
Analisis koefisien `LinearSVC` pada 25.000 fitur TF-IDF menunjukkan model klasik sangat bergantung pada kata kunci emosi eksplisit (leksikon afektif):
- **`sadness`**: kata bertema kesedihan dan kehilangan (*depressed*, *miserable*, *heartbroken*, *lonely*).
- **`joy`**: kata bertema kebahagiaan dan kepuasan (*happy*, *glad*, *excited*, *virtuous*).
- **`love`**: kata bertema kasih sayang (*loving*, *caring*, *romantic*, *passionate*).
- **`anger`**: kata bertema kemarahan dan frustrasi (*angry*, *furious*, *irritated*, *bitchy*).
- **`fear`**: kata bertema kecemasan dan bahaya (*scared*, *terrified*, *anxious*, *nervous*).
- **`surprise`**: kata bertema keterkejutan (*surprised*, *amazed*, *shocked*, `overwhelmed` dengan bobot `5,442`).

---

## 2. Error Analysis (n = 37.153 Data Uji)

| Metrik Kesalahan | Logistic Regression | Linear SVM | BiLSTM (PyTorch) |
|---|---:|---:|---:|
| **Total Error** | 1.247 (3,36%) | 1.035 (2,79%) | **416 (1,12%)** |
| **Kasus Semua Model Salah** | 243 (0,65%) | 243 (0,65%) | 243 (0,65%) |
| **BiLSTM Benar saat Kedua TF-IDF Salah** | — | — | **643 kasus** |

### A. Mengapa BiLSTM Mengungguli TF-IDF (643 Kasus)?
Model *bag-of-words* (TF-IDF) gagal ketika kalimat mengandung **pergeseran sentimen (*sentiment shift*)** atau kata negatif di awal kalimat:
> *"i was totally ashamed but two hours and much aching of arms and shoulders later the job is done and i feel extremely virtuous"*
- **Aktual**: `joy`
- **Logistic Regression & Linear SVM**: memprediksi `sadness` (terjebak bobot kata `ashamed` dan `aching`).
- **BiLSTM**: memprediksi `joy` dengan benar karena membaca konteks sekuensial hingga klausa penutup (*"extremely virtuous"*).

### B. Pola Kesalahan Tersisa pada BiLSTM
Pasangan kesalahan terbanyak pada BiLSTM (`416` total error):
1. `joy -> anger` (**81** kasus) & `sadness -> anger` (**80** kasus) — sering terjadi pada fragmen kalimat pendek/implisit tanpa kata emosi eksplisit (misal `"the death of a friend"` atau `"while dancing in a restaurant last week"`).
2. `fear -> anger` (**52** kasus) — tumpang tindih konteks ancaman/konflik (*"two guys were fighting murderously..."*).
3. `fear -> surprise` (**26** kasus) — dipicu kata polisemi/ambigu seperti `"overwhelmed"` (*"i feel overwhelmed by this burdensome weight..."*).

---

## 3. Analisis Trade-off Komputasi Skala Big Data

| Model | Accuracy | Macro F1 | Train Time | Inference Time (37.153 tweet) | Throughput Inferensi |
|---|---:|---:|---:|---:|---:|
| **Logistic Regression (TF-IDF)** | 96,64% | 0,9575 | 25,43 dtk | 0,0118 dtk | 3.148.559,3 tweet/dtk |
| **Linear SVM (TF-IDF)** | 97,21% | 0,9651 | 26,49 dtk | **0,0098 dtk** | **3.791.122,4 tweet/dtk** |
| **BiLSTM (PyTorch CPU)** | **98,88%** | **0,9858** | 1.295,23 dtk | 13,9543 dtk | 2.662,5 tweet/dtk |

- **Linear SVM** melatih **48,9x lebih cepat** dan melakukan inferensi **1.424x lebih cepat** dibanding BiLSTM di CPU dengan selisih akurasi hanya `1,67%`.

---

## 4. Rekomendasi Teknis & Praktis
1. **Produksi Berorientasi Akurasi Maksimal & Deteksi Kelas Minoritas**: Gunakan **BiLSTM** (Macro F1 `0,9858`, F1 kelas minoritas `surprise` `0,9790`) yang dijalankan pada akselerator **GPU** untuk mempercepat pelatihan dan inferensi *batch*.
2. **Produksi Real-Time Streaming Skala Jutaan Tweet (CPU-Only / Low Latency)**: Gunakan **Linear SVM (TF-IDF)** dengan throughput **~3,79 juta tweet/detik** dan akurasi **97,21%**, atau terapkan **arsitektur *two-stage cascade*** (Linear SVM sebagai filter cepat untuk prediksi berkeyakinan tinggi, lalu eskalasi ke BiLSTM hanya untuk sampel ambigu).
3. **Pengembangan Lanjutan**: Untuk menangani kalimat implisit dan polisemi (seperti kata `"overwhelmed"`), eksperimen lanjutan dapat menguji model *pre-trained Transformer* (*fine-tuned* DistilBERT/RoBERTa) serta mempertimbangkan skema *multi-label classification* mengingat temuan 22.295 teks berlabel ganda pada data mentah.
