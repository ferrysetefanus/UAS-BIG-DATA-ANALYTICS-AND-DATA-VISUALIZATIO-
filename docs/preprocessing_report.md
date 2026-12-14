# Laporan Preprocessing & Feature Engineering — Tahap 3

## 1. Hasil Profiling Data Mentah (Justifikasi Metodologi)
- **Kualitas & Noise Teks**: Pada `416.809` baris awal `dair-ai/emotion`, jumlah URL, `@mention`, `#hashtag`, angka, huruf kapital, dan karakter non-ASCII tercatat **0** (dataset sumber CARER telah dinormalisasi sebelumnya). Pipeline tetap menerapkan pembersihan defensif (*lowercasing*, regex URL/mention/non-alfabet, normalisasi spasi) agar kompatibel dengan teks media sosial mentah.
- **Analisis Konflik Label**: Ditemukan **22.295** teks unik (**44.650** baris) dengan label emosi ganda. Pasangan emosi yang paling sering bertumpang tindih secara semantik:
  1. `joy vs love` (**10.119** teks)
  2. `fear vs surprise` (**3.729** teks)
  3. `sadness vs anger` (**2.695** teks)
  4. `anger vs fear` (**2.214** teks)
  5. `sadness vs fear` (**2.138** teks)
- **Analisis Ukuran Vocabulary**:
  - Total token unik mentah: **75.302**
  - Token dengan frekuensi $\ge 5$: **22.767**
  - Token dengan frekuensi $\ge 10$: **15.332**
  - Token dengan frekuensi $\ge 20$: **10.093**

---

## 2. Tahapan Pembersihan & Deduplikasi
| Tahap | Jumlah Baris | Selisih |
|---|---:|---:|
| Dataset awal (`unsplit`) | 416.809 | — |
| Setelah pembersihan teks & cek string kosong | 416.809 | 0 |
| Hapus duplikat persis (`text` + `label`) | 416.123 | -686 |
| Hapus teks berlabel konflik (`nunique(label) > 1`) | **371.527** | -44.596 |

- **Retensi Data Bersih**: **89,14%** (**371.527** tweet unik tanpa kontradiksi label dan bebas *train-test data leakage*).

---

## 3. Stratified Split (80% / 10% / 10%)
Pembagian data dilakukan dengan `random_state = 42` secara *stratified* untuk menjaga proporsi 6 kelas emosi di seluruh partisi:

| Kelas Emosi | Train (80%) | Validation (10%) | Test (10%) |
|---|---:|---:|---:|
| `sadness` | 92.835 | 11.604 | 11.605 |
| `joy` | 103.491 | 12.937 | 12.936 |
| `love` | 19.502 | 2.438 | 2.438 |
| `anger` | 41.862 | 5.232 | 5.233 |
| `fear` | 31.667 | 3.959 | 3.958 |
| `surprise` | 7.864 | 983 | 983 |
| **Total** | **297.221** | **37.153** | **37.153** |

---

## 4. Ekstraksi Fitur (Feature Engineering)
- **TF-IDF Vectorizer** (untuk model Machine Learning klasik di Tahap 4):
  - `ngram_range = (1, 2)` (unigram & bigram)
  - `max_features = 25000`, `min_df = 5`, `sublinear_tf = True`
  - **Anti-Leakage**: `fit_transform` hanya dijalankan pada data **Train**, lalu `transform` pada **Validation** dan **Test**.
  - Dimensi matriks: `X_train = (297.221, 25.000)` (`nnz = 7.180.322`), `X_val = (37.153, 25.000)`, `X_test = (37.153, 25.000)`.
- **Tokenisasi Deep Learning / Transformer (Tahap 4)**: Menggunakan partisi bersih `data/processed/{train,val,test}.parquet` dengan `max_length = 64` (mengacu pada temuan EDA bahwa P95 panjang teks $\le 43$ kata).
