# Analisis Komparatif Pendekatan Machine Learning Klasik dan Deep Learning untuk Klasifikasi Emosi Teks Media Sosial Skala Besar

**Ferry Setefanus**<sup>1*</sup>  
<sup>1</sup>Program Studi Magister Teknik Informatika, Fakultas Ilmu Komputer  
*Catatan: Mata Kuliah Big Data and Visualization — Dosen Pengampu: Dr. Tukiyat, M.Si*  
Email: `ferrysetefanus@student.ac.id` *(sesuaikan dengan email resmi institusi)*

---

## Abstrak

Pertumbuhan data teks tidak terstruktur di media sosial menuntut sistem klasifikasi emosi otomatis yang tidak hanya akurat, tetapi juga efisien secara komputasi pada skala *Big Data*. Penelitian ini membandingkan kinerja dan efisiensi komputasi dua algoritma *Machine Learning* klasik berbasis TF-IDF—yaitu **Logistic Regression** dan **Linear Support Vector Machine (LinearSVC)**—dengan arsitektur *Deep Learning* **Bidirectional Long Short-Term Memory (BiLSTM)** pada korpus berskala besar **Twitter Emotion (`dair-ai/emotion`, konfigurasi `unsplit`)** yang terdiri dari **416.809** tweet dalam enam kelas emosi (*sadness, joy, love, anger, fear, surprise*). Eksplorasi data mengungkap ketidakseimbangan kelas ekstrem dengan rasio **9,42x** antara kelas mayoritas (`joy`, 33,84%) dan minoritas (`surprise`, 3,59%), serta **22.295** teks unik (**44.650** baris) yang memiliki label emosi konflik. Pipeline *preprocessing* defensif diterapkan untuk menghapus duplikat persis (`686` baris) dan seluruh baris berlabel konflik (`44.596` baris) guna mencegah *label noise* serta *train–test data leakage*, sehingga menghasilkan **371.527** tweet unik bersih (retensi **89,14%**) yang dibagi secara *stratified* 80/10/10 (**297.221** latih, **37.153** validasi, **37.153** uji). Hasil evaluasi pada data uji menunjukkan **BiLSTM** mencapai kinerja tertinggi dengan *Accuracy* **98,88%**, *Macro F1-Score* **0,9858**, dan *Weighted F1-Score* **0,9888**, mengungguli **Linear SVM** (*Accuracy* **97,21%**, *Macro F1* **0,9651**) dan **Logistic Regression** (*Accuracy* **96,64%**, *Macro F1* **0,9575**). Analisis kesalahan menunjukkan BiLSTM berhasil mengoreksi **643** kasus yang gagal diprediksi oleh kedua model TF-IDF akibat pergeseran sentimen dalam kalimat. Namun, dari aspek efisiensi *Big Data*, **Linear SVM** melatih **48,9x lebih cepat** (`26,49` detik vs `1.295,23` detik di CPU) dan mencatat *throughput* inferensi **~3,79 juta tweet/detik** (**1.424x lebih cepat** dari BiLSTM). Temuan ini mendasari rekomendasi arsitektur *two-stage cascade* dan pemilihan model berbasis kebutuhan latensi produksi.

**Kata Kunci**: *Big Data*, Klasifikasi Emosi, *Natural Language Processing*, TF-IDF, *Linear SVM*, *BiLSTM*.

---

## Abstract

The rapid growth of unstructured social media text requires automated emotion classification systems that are both accurate and computationally efficient at Big Data scale. This study compares the predictive performance and computational efficiency of two classical TF-IDF-based Machine Learning algorithms—**Logistic Regression** and **Linear Support Vector Machine (LinearSVC)**—against a **Bidirectional Long Short-Term Memory (BiLSTM)** Deep Learning architecture on the large-scale **Twitter Emotion (`dair-ai/emotion`, `unsplit`)** corpus comprising **416,809** tweets across six emotion classes (*sadness, joy, love, anger, fear, surprise*). Exploratory data analysis revealed severe class imbalance with a **9.42x** ratio between the majority class (`joy`, 33.84%) and minority class (`surprise`, 3.59%), alongside **22,295** unique texts (**44,650** rows) carrying conflicting emotion labels. A defensive preprocessing pipeline removed exact duplicates (`686` rows) and conflicting-label rows (`44,596` rows) to eliminate label noise and train-test data leakage, yielding **371,527** clean unique tweets (**89.14%** retention) split via stratified sampling into 80% training (`297,221`), 10% validation (`37,153`), and 10% testing (`37,153`). Experimental results demonstrate that **BiLSTM** achieves the highest predictive performance with **98.88%** accuracy, **0.9858** Macro F1-score, and **0.9888** Weighted F1-score, outperforming **Linear SVM** (**97.21%** accuracy, **0.9651** Macro F1) and **Logistic Regression** (**96.64%** accuracy, **0.9575** Macro F1). Error analysis confirms that BiLSTM resolves **643** test cases misclassified by both TF-IDF models due to intra-sentence sentiment shifts. Conversely, **Linear SVM** trains **48.9x faster** (`26.49s` vs `1,295.23s` on CPU) and achieves an inference throughput of **~3.79 million tweets/second** (**1,424x faster** than BiLSTM), informing practical deployment trade-offs for large-scale streaming pipelines.

**Keywords**: *Big Data*, *Emotion Classification*, *Natural Language Processing*, TF-IDF, *Linear SVM*, *BiLSTM*.

---

## 1. Pendahuluan

Ledakan volume data teks tidak terstruktur di platform media sosial seperti Twitter/X menghasilkan ratusan juta unggahan setiap hari yang merepresentasikan opini, sentimen, dan kondisi emosional publik secara *real-time*. Dalam ekosistem *Big Data Analytics*, kemampuan mengekstraksi sinyal emosi secara otomatis (*emotion recognition*) memiliki nilai strategis tinggi untuk pemantauan kesehatan mental masyarakat, analisis respons krisis, manajemen reputasi merek, hingga sistem rekomendasi berbasis konteks afektif.

Meskipun demikian, klasifikasi emosi pada teks media sosial berskala ratusan ribu hingga jutaan dokumen menghadapi tiga tantangan utama: (1) **ketidakseimbangan kelas (*class imbalance*)** di mana emosi tertentu seperti `joy` dan `sadness` jauh lebih dominan dibandingkan `surprise` atau `love`; (2) **ambiguitas dan konflik label (*label noise*)** akibat metode pengumpulan data berbasis *distant supervision* (tagar/hashtag); serta (3) **kompromi (*trade-off*) antara akurasi semantik dan efisiensi komputasi** saat memilih antara model *Machine Learning* klasik berbasis *bag-of-words* (TF-IDF) dengan model *Deep Learning* sekuensial.

Penelitian ini bertujuan melakukan kajian komparatif yang terukur pada skala *Big Data* dengan kontribusi sebagai berikut:
1. Melakukan audit kualitas data dan eksplorasi mendalam (*Exploratory Data Analysis* serta visualisasi statis dan interaktif) pada **416.809** tweet dataset `dair-ai/emotion` (`unsplit`).
2. Merancang *pipeline* pembersihan data bebas *data leakage* melalui penghapusan duplikat persis dan resolusi konflik label, yang menghasilkan **371.527** tweet unik bersih.
3. Membandingkan tiga model hibrida (**Logistic Regression**, **Linear SVM**, dan **BiLSTM**) dengan pembobotan kelas seimbang (*balanced class weights*) menggunakan metrik *Accuracy*, *Macro F1-Score*, *Weighted F1-Score*, *Confusion Matrix*, serta *throughput* inferensi.
4. Menyajikan interpretasi fitur, *error analysis* kuantitatif–kualitatif, dan rekomendasi arsitektur berbasis *trade-off* komputasi untuk implementasi sistem *Big Data*.

---

## 2. Tinjauan Pustaka

Pengenalan emosi pada teks (*text-based emotion recognition*) merupakan perluasan dari analisis sentimen yang mengklasifikasikan dokumen ke dalam kategori afektif diskrit seperti enam emosi dasar Ekman (*sadness, joy, love, anger, fear, surprise*). Saravia et al. [1] memperkenalkan korpus **CARER** (`dair-ai/emotion`) menggunakan representasi afektif kontekstual dari data Twitter berbahasa Inggris yang dikumpulkan melalui *distant supervision*.

Pada pendekatan *Machine Learning* klasik, pembobotan **Term Frequency–Inverse Document Frequency (TF-IDF)** [2] yang dikombinasikan dengan pengklasifikasi linear seperti **Logistic Regression** dan **Support Vector Machine (SVM)** [3] telah lama menjadi *baseline* yang sangat kompetitif untuk klasifikasi teks berdimensi tinggi karena sifat vektornya yang jarang (*sparse*) dan efisien di memori [4]. Namun, representasi *bag-of-words* tidak memodelkan urutan kata maupun ketergantungan konteks jarak jauh.

Untuk mengatasi keterbatasan tersebut, arsitektur **Long Short-Term Memory (LSTM)** [5] dan varian dua arahnya (**Bidirectional LSTM / BiLSTM**) memproses urutan token dari kiri-ke-kanan dan kanan-ke-kiri secara simultan sehingga mampu menangkap pergeseran makna, negasi, dan konteks klausa akhir dalam kalimat [6]. Dalam skala *Big Data*, pemilihan antara model linear TF-IDF dan BiLSTM perlu mempertimbangkan bukan hanya selisih metrik F1, tetapi juga latensi pelatihan dan *throughput* inferensi [7].

---

## 3. Metodologi Penelitian

Alur penelitian dirancang secara sistematis dalam lima tahapan utama: (1) pengumpulan dan validasi dataset, (2) eksplorasi data dan visualisasi, (3) *preprocessing* dan rekayasa fitur, (4) pemodelan dan evaluasi komparatif, serta (5) interpretasi dan *error analysis*.

### 3.1 Dataset Penelitian
Dataset yang digunakan adalah **`dair-ai/emotion` (konfigurasi `unsplit`)** yang diakses secara publik melalui Hugging Face Datasets [1]. Dataset ini berisi **416.809** pesan Twitter berbahasa Inggris dengan dua kolom (`text`: string, `label`: int64) dan ukuran memori `44,93 MB`, tanpa *missing values* maupun string kosong.

### 3.2 Eksplorasi Data (EDA) dan Profiling Awal
Analisis distribusi awal menunjukkan ketimpangan kelas dengan rasio **9,42x** antara kelas terbanyak (`joy`: `141.067` / `33,84%`) dan kelas tersedikit (`surprise`: `14.972` / `3,59%`). Statistik panjang teks menunjukkan rata-rata `18,49–20,82` kata per kelas dengan persentil ke-95 (`P95`) berada pada `40–43` kata (maksimum `178` kata).

*Profiling* kualitas teks mentah mencatat `0` kemunculan URL, `@mention`, `#hashtag`, angka, maupun karakter non-ASCII karena korpus sumber CARER telah dinormalisasi sebelumnya. Namun, ditemukan **22.295** teks unik (**44.650** baris mentah) yang memiliki label emosi ganda (*conflicting labels*), dengan pasangan konflik terbanyak adalah `joy vs love` (`10.119` teks) dan `fear vs surprise` (`3.729` teks). Selain itu, korpus mentah memiliki `75.302` token unik, di mana `22.767` token muncul $\ge 5$ kali.

### 3.3 Preprocessing dan Rekayasa Fitur
Untuk menjamin validitas evaluasi dan mencegah *train–test data leakage*, diterapkan *pipeline* berikut:
1. **Pembersihan Teks Defensif**: *lowercasing*, penghapusan pola URL/mention/karakter non-alfabet, dan normalisasi spasi.
2. **Deduplikasi & Resolusi Konflik Label**: menghapus **686** baris duplikat persis (`text` + `label` identik), lalu menghapus seluruh **44.596** baris yang memiliki `nunique(label) > 1` untuk menghilangkan kontradiksi label *single-label*. Tahap ini menyisakan **371.527** tweet unik bersih (retensi **89,14%**).
3. **Stratified Split (80/10/10)**: membagi data dengan `random_state = 42` menjadi **Train (`297.221`)**, **Validation (`37.153`)**, dan **Test (`37.153`)**.
4. **Ekstraksi Fitur**:
   - **TF-IDF** (untuk Logistic Regression & Linear SVM): `ngram_range=(1, 2)`, `max_features=25.000`, `min_df=5`, dan `sublinear_tf=True` yang di-*fit* **hanya pada data Train** (`X_train = (297.221, 25.000)` dengan `7.180.322` entri non-nol).
   - **Tokenisasi Sekuensial** (untuk BiLSTM): kosakata dibangun dari data Train (`min_freq=5`, menghasilkan `19.212` token termasuk `<PAD>` dan `<UNK>`) dengan panjang sekuens `max_len=64` (mencakup >95% data berdasarkan P95 EDA).

### 3.4 Arsitektur Model & Metrik Evaluasi
Tiga model dibandingkan dengan penanganan *class imbalance* menggunakan pembobotan kelas seimbang (`balanced`):
1. **Logistic Regression (TF-IDF)**: *tuning* parameter `C` $\in \{0,5; 1,0; 2,0\}$ pada set validasi (`max_iter=500`).
2. **Linear SVM (`LinearSVC`, TF-IDF)**: *tuning* parameter `C` $\in \{0,1; 0,5; 1,0\}$ pada set validasi.
3. **BiLSTM (PyTorch)**: lapisan `Embedding(19.212, 64)` $\rightarrow$ `Dropout(0,3)` $\rightarrow$ `BiLSTM(64, hidden=64)` $\rightarrow$ penggabungan *Global Average Pooling* dan *Global Max Pooling* (256-dim) $\rightarrow$ `Dropout(0,3)` $\rightarrow$ `Linear(256, 6)`. Model dilatih 4 *epoch* (`batch_size=512`, `AdamW lr=2e-3`, `CrossEntropyLoss` berbobot kelas) pada CPU dengan pemilihan *checkpoint* terbaik berdasarkan *Validation Macro F1*.

Evaluasi dilakukan pada data uji (`n = 37.153`) menggunakan **Accuracy**, **Precision (Macro)**, **Recall (Macro)**, **Macro F1-Score**, **Weighted F1-Score**, **Confusion Matrix**, serta **waktu latih** dan **waktu inferensi**.

---

## 4. Hasil dan Pembahasan

### 4.1 Hasil Eksplorasi Data (EDA)
Distribusi kelas dan karakteristik panjang teks pada dataset mentah divisualisasikan pada Gambar 1 dan Gambar 2, sedangkan pola kata dominan per kelas ditunjukkan pada Gambar 3 dan Gambar 4.

![Distribusi Kelas Emosi](file:///C:/D/DS/PROJECT/uas-big-data-analytics-and-data-visualization/reports/figures/static/fig01_class_distribution.png)
*Gambar 1. Distribusi 6 kelas emosi pada dataset Twitter Emotion (`n = 416.809`), menunjukkan rasio imbalance `9,42x` antara `joy` dan `surprise`.*

![Distribusi Panjang Teks](file:///C:/D/DS/PROJECT/uas-big-data-analytics-and-data-visualization/reports/figures/static/fig02_text_length_distribution.png)
*Gambar 2. Distribusi panjang kata per kelas emosi (kiri) dan histogram keseluruhan dengan garis mean & median (kanan).*

![Top 10 Unigram per Kelas](file:///C:/D/DS/PROJECT/uas-big-data-analytics-and-data-visualization/reports/figures/static/fig03_top_ngrams_per_emotion.png)
*Gambar 3. Sepuluh kata (unigram) paling dominan pada masing-masing kelas emosi.*

![WordCloud per Kelas](file:///C:/D/DS/PROJECT/uas-big-data-analytics-and-data-visualization/reports/figures/static/fig04_wordcloud_per_emotion.png)
*Gambar 4. WordCloud untuk memvisualisasikan kepadatan istilah afektif pada enam kelas emosi.*

### 4.2 Perbandingan Kinerja 3 Model Klasifikasi
Berdasarkan *tuning* pada set validasi, konfigurasi terbaik masing-masing model adalah `C = 2,0` untuk Logistic Regression (Val Macro-F1 `0,9589`), `C = 1,0` untuk Linear SVM (Val Macro-F1 `0,9682`), dan epoch ke-4 untuk BiLSTM (Val Macro-F1 `0,9861`). Ringkasan evaluasi pada data uji (`n = 37.153`) disajikan pada Tabel 1 dan Tabel 2, serta divisualisasikan pada Gambar 5 dan Gambar 6.

**Tabel 1. Perbandingan Kinerja dan Efisiensi Komputasi pada Data Uji (`n = 37.153`)**

| Model | Accuracy | Precision (Macro) | Recall (Macro) | Macro F1 | Weighted F1 | Waktu Latih (dtk) | Waktu Inferensi (dtk) | Throughput (tweet/dtk) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Logistic Regression (TF-IDF) | 96,64% | 0,9441 | 0,9724 | 0,9575 | 0,9666 | 25,43 | 0,0118 | 3.148.559,3 |
| Linear SVM (TF-IDF) | 97,21% | 0,9593 | 0,9711 | 0,9651 | 0,9722 | 26,49 | **0,0098** | **3.791.122,4** |
| **BiLSTM (PyTorch)** | **98,88%** | **0,9820** | **0,9897** | **0,9858** | **0,9888** | 1.295,23 | 13,9543 | 2.662,5 |

**Tabel 2. Perbandingan F1-Score per Kelas Emosi**

| Kelas Emosi | Logistic Regression | Linear SVM | BiLSTM (PyTorch) |
|---|---:|---:|---:|
| `sadness` | 0,9720 | 0,9770 | **0,9922** |
| `joy` | 0,9742 | 0,9777 | **0,9934** |
| `love` | 0,9493 | 0,9616 | **0,9925** |
| `anger` | 0,9591 | 0,9650 | **0,9754** |
| `fear` | 0,9541 | 0,9623 | **0,9822** |
| `surprise` (minoritas) | 0,9366 | 0,9467 | **0,9790** |

![Perbandingan Metrik 3 Model](file:///C:/D/DS/PROJECT/uas-big-data-analytics-and-data-visualization/reports/figures/static/fig05_model_comparison_metrics.png)
*Gambar 5. Perbandingan Accuracy, Macro F1-Score, dan Weighted F1-Score ketiga model pada data uji.*

![Confusion Matrix 3 Model](file:///C:/D/DS/PROJECT/uas-big-data-analytics-and-data-visualization/reports/figures/static/fig06_confusion_matrices.png)
*Gambar 6. Normalized Confusion Matrix untuk Logistic Regression, Linear SVM, dan BiLSTM.*

### 4.3 Interpretasi Fitur dan Error Analysis
Ekstraksi koefisien Linear SVM (Gambar 7) memperlihatkan bahwa model berbasis TF-IDF sangat bergantung pada kata kunci afektif eksplisit (misal `overwhelmed` berbobot `5,442` untuk `surprise`). Ketika kalimat mengandung pergeseran sentimen, pendekatan *bag-of-words* mudah terkecoh.

![Top Fitur TF-IDF LinearSVC](file:///C:/D/DS/PROJECT/uas-big-data-analytics-and-data-visualization/reports/figures/static/fig07_top_tfidf_features_linearsvc.png)
*Gambar 7. Sepuluh fitur TF-IDF dengan bobot koefisien tertinggi per kelas emosi pada Linear SVM.*

Pada data uji (`37.153` tweet), total kesalahan prediksi Logistic Regression adalah `1.247` (`3,36%`), Linear SVM `1.035` (`2,79%`), dan **BiLSTM hanya `416` (`1,12%`)**. Secara khusus, **BiLSTM memprediksi benar pada 643 kasus di mana kedua model TF-IDF salah**. Sebagai contoh pada kalimat *"i was totally ashamed but two hours and much aching of arms and shoulders later the job is done and i feel extremely virtuous"* (label aktual: `joy`), baik Logistic Regression maupun Linear SVM memprediksi `sadness` karena kemunculan kata `ashamed` dan `aching`, sedangkan BiLSTM menangkap konteks sekuensial hingga klausa penutup (*"extremely virtuous"*) dan memprediksi `joy` secara tepat.

Sementara itu, kesalahan tersisa pada BiLSTM didominasi oleh pasangan `joy -> anger` (`81` kasus), `sadness -> anger` (`80` kasus), `fear -> anger` (`52` kasus), dan `fear -> surprise` (`26` kasus) seperti dirangkum pada Gambar 8—umumnya pada fragmen kalimat pendek tanpa kata emosi eksplisit (misal *"the death of a friend"*) atau kata polisemi seperti *"overwhelmed"*.

![Perbandingan Pasangan Error](file:///C:/D/DS/PROJECT/uas-big-data-analytics-and-data-visualization/reports/figures/static/fig08_error_pairs_comparison.png)
*Gambar 8. Perbandingan enam pasangan kesalahan prediksi terbanyak antara Linear SVM dan BiLSTM.*

### 4.4 Implikasi & Rekomendasi Skala Big Data
Terdapat *trade-off* yang jelas antara akurasi dan efisiensi komputasi: **BiLSTM** unggul di semua kelas (termasuk `love` dengan recall 100%: `2.438/2.438` dan `surprise` F1 `0,9790`), namun membutuhkan waktu latih `1.295,23` detik di CPU. Sebaliknya, **Linear SVM** melatih **48,9x lebih cepat** (`26,49` detik) dengan *throughput* inferensi **3,79 juta tweet/detik**. Oleh karena itu, direkomendasikan:
1. Menggunakan **BiLSTM pada infrastruktur GPU** untuk sistem yang memprioritaskan akurasi maksimal dan deteksi kelas minoritas.
2. Menggunakan **Linear SVM (TF-IDF)** untuk pemrosesan *real-time streaming* berthroughput tinggi di CPU, atau menerapkan **arsitektur *two-stage cascade*** (Linear SVM sebagai penyaring cepat, dan BiLSTM hanya untuk sampel berkeyakinan rendah).

---

## 5. Kesimpulan dan Saran

Penelitian ini membuktikan bahwa penghapusan konflik label dan *class weighting* yang tepat memungkinkan pemodelan klasifikasi emosi berskala besar (`371.527` tweet unik bersih) mencapai performa sangat tinggi. **BiLSTM (PyTorch)** merupakan model terbaik dari sisi akurasi (**98,88%**) dan *Macro F1-Score* (**0,9858**), sementara **Linear SVM (TF-IDF)** menawarkan keseimbangan terbaik untuk sistem *Big Data* berlatensi rendah (*Accuracy* **97,21%**, *throughput* **~3,79 juta tweet/detik**). Untuk pengembangan selanjutnya, disarankan mengeksplorasi *fine-tuning* model Transformer (seperti DistilBERT/RoBERTa) pada GPU serta pendekatan *multi-label classification* untuk mengakomodasi kalimat dengan emosi ganda secara alami.

---

## Daftar Pustaka

[1] E. Saravia, H.-C. T. Liu, Y.-H. Huang, J. Wu, and Y.-S. Chen, "CARER: Contextualized Affect Representations for Emotion Recognition," in *Proceedings of the 2018 Conference on Empirical Methods in Natural Language Processing (EMNLP)*, Brussels, Belgium, 2018, pp. 3687–3697, doi: `10.18653/v1/D18-1404`.  
[2] G. Salton and C. Buckley, "Term-weighting approaches in automatic text retrieval," *Information Processing & Management*, vol. 24, no. 5, pp. 513–523, 1988.  
[3] C. Cortes and V. Vapnik, "Support-vector networks," *Machine Learning*, vol. 20, no. 3, pp. 273–297, 1995.  
[4] F. Pedregosa *et al.*, "Scikit-learn: Machine Learning in Python," *Journal of Machine Learning Research*, vol. 12, pp. 2825–2830, 2011.  
[5] S. Hochreiter and J. Schmidhuber, "Long Short-Term Memory," *Neural Computation*, vol. 9, no. 8, pp. 1735–1780, 1997.  
[6] A. Graves, S. Fernández, and J. Schmidhuber, "Bidirectional LSTM networks for improved phoneme classification and recognition," in *International Conference on Artificial Neural Networks (ICANN)*, 2005, pp. 799–804.  
[7] A. Paszke *et al.*, "PyTorch: An Imperative Style, High-Performance Deep Learning Library," in *Advances in Neural Information Processing Systems (NeurIPS)*, vol. 32, 2019, pp. 8024–8035.
