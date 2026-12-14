# Profil Dataset — Tahap 1: Pengumpulan & Validasi Dataset

## 1. Identitas & Sumber Resmi Dataset
- **Nama Dataset**: Twitter Emotion Recognition (`dair-ai/emotion`, konfigurasi `unsplit`)
- **Sumber Publik**: Hugging Face Datasets — https://huggingface.co/datasets/dair-ai/emotion
- **Publikasi Rujukan (Paper)**:
  > Saravia, E., Liu, H.-C. T., Huang, Y.-H., Wu, J., & Chen, Y.-S. (2018). *CARER: Contextualized Affect Representations for Emotion Recognition*. Proceedings of the 2018 Conference on Empirical Methods in Natural Language Processing (EMNLP), pp. 3687–3697. DOI: `10.18653/v1/D18-1404`
- **Topik UAS**: Kelompok 2 — Klasifikasi (*Text Mining / NLP*, 6 kelas emosi)

---

## 2. Dimensi, Skema, & Penggunaan Memori
| Atribut | Nilai |
|---|---|
| **Jumlah Baris** | `416.809` tweet |
| **Jumlah Kolom** | `2` (`text`, `label`) |
| **Tipe Data** | `text`: `str`, `label`: `int64` |
| **Ukuran Memori (RAM)** | `44,93 MB` |

---

## 3. Hasil Validasi Kualitas Data
- **Missing Values (`NaN`)**: `0` pada kolom `text`, `0` pada kolom `label`
- **Teks Kosong / Hanya Spasi**: `0`
- **Duplikat**:
  - Duplikat baris persis (`text` + `label` sama): **686** baris
  - Duplikat `text` total: **22.987** baris
  - Teks identik dengan label emosi berbeda (*conflicting labels*): **22.295** teks unik
- **Statistik Panjang Teks**:
  - **Karakter**: min `2`, median `86,0`, rata-rata `97,03`, maks `830`
  - **Kata**: min `1`, median `17,0`, rata-rata `19,21`, maks `178`

---

## 4. Distribusi Kelas Emosi
Dataset memiliki 6 kelas emosi dengan kondisi **ketidakseimbangan kelas (*class imbalance*)** yang cukup signifikan (`joy` 33,84% vs `surprise` 3,59%):

| Label ID | Nama Emosi | Jumlah Data | Persentase |
|---:|---|---:|---:|
| `0` | `sadness` | 121.187 | 29,07% |
| `1` | `joy` | 141.067 | 33,84% |
| `2` | `love` | 34.554 | 8,29% |
| `3` | `anger` | 57.317 | 13,75% |
| `4` | `fear` | 47.712 | 11,45% |
| `5` | `surprise` | 14.972 | 3,59% |
| **Total** | | **416.809** | **100,00%** |

---

## 5. Implikasi untuk Tahap Selanjutnya
1. **Tahap 2 (EDA & Visualisasi)**: Perlu mengeksplorasi pola kata dominan per kelas serta memvisualisasikan ketimpangan distribusi kelas secara statis dan interaktif.
2. **Tahap 3 (Preprocessing)**: Perlu menangani **686 duplikat persis** dan memutuskan strategi penanganan **22.295 teks dengan label konflik** sebelum *stratified split* agar tidak terjadi *data leakage* antara data latih dan data uji.
3. **Tahap 4 (Pemodelan & Evaluasi)**: Karena adanya *class imbalance*, metrik utama perbandingan model wajib menyertakan **Macro F1-Score** dan **Weighted F1-Score**, bukan hanya *Accuracy*.
