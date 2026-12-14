"""
Tahap 6: Generator Artikel Ilmiah (.docx) Sesuai Format Jurnal Informatika Universitas Pamulang (JIUP - Sinta 3)
Spesifikasi JIUP UNPAM:
  - Kertas A4, margin 2.5 cm, spasi tunggal (single-spaced)
  - Font Times New Roman 11 pt untuk isi naskah, 10 pt untuk abstrak/tabel/caption
  - Maksimal 12 halaman (termasuk tabel, gambar, dan daftar pustaka)
  - Abstrak dwibahasa (Indonesia & Inggris) + Kata Kunci / Keywords
  - Struktur: Pendahuluan, Metode Penelitian, Hasil dan Pembahasan, Kesimpulan, Daftar Pustaka
"""

import json
from pathlib import Path

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Inches, Pt, RGBColor


def set_cell_shading(cell, fill_hex: str) -> None:
    """Memberikan warna latar pada sel tabel."""
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), fill_hex)
    tc_pr.append(shd)


def set_table_borders(table) -> None:
    """Mengatur border tabel bergaya akademis (horizontal top/bottom/header)."""
    tbl_pr = table._tbl.tblPr
    borders = OxmlElement("w:tblBorders")
    for name, val in [
        ("top", "single"),
        ("bottom", "single"),
        ("insideH", "single"),
        ("left", "none"),
        ("right", "none"),
        ("insideV", "none"),
    ]:
        el = OxmlElement(f"w:{name}")
        el.set(qn("w:val"), val)
        if val != "none":
            el.set(qn("w:sz"), "4")
            el.set(qn("w:space"), "0")
            el.set(qn("w:color"), "444444")
        borders.append(el)
    tbl_pr.append(borders)


def add_paragraph(
    doc: Document,
    text: str,
    size: int = 11,
    bold: bool = False,
    italic: bool = False,
    align=WD_ALIGN_PARAGRAPH.JUSTIFY,
    space_after: float = 4,
    space_before: float = 0,
    first_line_indent: float = 0.0,
) -> None:
    """Menambahkan paragraf berformat Times New Roman single-spaced."""
    p = doc.add_paragraph()
    p.alignment = align
    pf = p.paragraph_format
    pf.line_spacing = 1.0
    pf.space_before = Pt(space_before)
    pf.space_after = Pt(space_after)
    if first_line_indent > 0:
        pf.first_line_indent = Cm(first_line_indent)
    run = p.add_run(text)
    run.font.name = "Times New Roman"
    run.font.size = Pt(size)
    run.bold = bold
    run.italic = italic


def add_section_heading(doc: Document, title: str) -> None:
    """Menambahkan heading bab utama sesuai gaya JIUP."""
    add_paragraph(
        doc,
        title,
        size=11,
        bold=True,
        align=WD_ALIGN_PARAGRAPH.LEFT,
        space_before=8,
        space_after=4,
    )


def add_subsection_heading(doc: Document, title: str) -> None:
    """Menambahkan sub-heading."""
    add_paragraph(
        doc,
        title,
        size=11,
        bold=True,
        align=WD_ALIGN_PARAGRAPH.LEFT,
        space_before=6,
        space_after=3,
    )


def add_figure(doc: Document, img_path: Path, caption: str, width_inches: float = 5.2) -> None:
    """Menyisipkan gambar resolusi tinggi beserta caption di bawahnya."""
    if not img_path.exists():
        return
    p_img = doc.add_paragraph()
    p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_img.paragraph_format.space_before = Pt(4)
    p_img.paragraph_format.space_after = Pt(2)
    run_img = p_img.add_run()
    run_img.add_picture(str(img_path), width=Inches(width_inches))

    add_paragraph(
        doc,
        caption,
        size=9,
        italic=True,
        align=WD_ALIGN_PARAGRAPH.CENTER,
        space_after=6,
    )


def add_styled_table(
    doc: Document, caption: str, headers: list[str], rows: list[list[str]]
) -> None:
    """Menambahkan tabel dengan caption di atas dan gaya akademis."""
    add_paragraph(
        doc,
        caption,
        size=10,
        bold=True,
        align=WD_ALIGN_PARAGRAPH.CENTER,
        space_before=6,
        space_after=3,
    )
    table = doc.add_table(rows=1 + len(rows), cols=len(headers))
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    set_table_borders(table)

    # Header row
    hdr_cells = table.rows[0].cells
    for j, h in enumerate(headers):
        hdr_cells[j].text = ""
        p = hdr_cells[j].paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER if j > 0 else WD_ALIGN_PARAGRAPH.LEFT
        p.paragraph_format.line_spacing = 1.0
        run = p.add_run(h)
        run.font.name = "Times New Roman"
        run.font.size = Pt(9.5)
        run.bold = True
        set_cell_shading(hdr_cells[j], "E8EEF5")

    # Data rows
    for i, row in enumerate(rows):
        cells = table.rows[i + 1].cells
        for j, val in enumerate(row):
            cells[j].text = ""
            p = cells[j].paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.RIGHT if j > 0 else WD_ALIGN_PARAGRAPH.LEFT
            p.paragraph_format.line_spacing = 1.0
            run = p.add_run(val)
            run.font.name = "Times New Roman"
            run.font.size = Pt(9.5)

    add_paragraph(doc, "", size=6, space_after=2)


def main() -> None:
    project_root = Path(__file__).resolve().parent.parent
    static_dir = project_root / "reports" / "figures" / "static"
    out_docx = project_root / "paper" / "paper_jiup_unpam_sinta3.docx"
    out_docx.parent.mkdir(parents=True, exist_ok=True)

    # Muat ringkasan metrik untuk memastikan konsistensi angka
    mod_res = json.loads((project_root / "reports" / "modeling_results.json").read_text(encoding="utf-8"))["models"]
    prep_res = json.loads((project_root / "reports" / "preprocessing_summary.json").read_text(encoding="utf-8"))
    interp_res = json.loads((project_root / "reports" / "interpretation_summary.json").read_text(encoding="utf-8"))

    doc = Document()

    # Konfigurasi halaman A4, margin 2.5 cm
    for section in doc.sections:
        section.page_width = Cm(21.0)
        section.page_height = Cm(29.7)
        section.top_margin = Cm(2.5)
        section.bottom_margin = Cm(2.5)
        section.left_margin = Cm(2.5)
        section.right_margin = Cm(2.5)

    # Header jurnal di halaman pertama
    p_hdr = doc.add_paragraph()
    p_hdr.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    r_hdr = p_hdr.add_run("Jurnal Informatika Universitas Pamulang (JIUP) — Format SINTA 3")
    r_hdr.font.name = "Times New Roman"
    r_hdr.font.size = Pt(8.5)
    r_hdr.italic = True
    r_hdr.font.color.rgb = RGBColor(100, 100, 100)

    # Judul
    add_paragraph(
        doc,
        "ANALISIS KOMPARATIF PENDEKATAN MACHINE LEARNING KLASIK DAN DEEP LEARNING UNTUK KLASIFIKASI EMOSI TEKS MEDIA SOSIAL SKALA BESAR",
        size=13,
        bold=True,
        align=WD_ALIGN_PARAGRAPH.CENTER,
        space_before=4,
        space_after=6,
    )

    # Penulis & Afiliasi
    add_paragraph(
        doc,
        "Ferry Setefanus¹*",
        size=11,
        bold=True,
        align=WD_ALIGN_PARAGRAPH.CENTER,
        space_after=2,
    )
    add_paragraph(
        doc,
        "¹Program Studi Magister Teknik Informatika, Fakultas Ilmu Komputer, Universitas Pamulang\nJl. Raya Puspitek No. 46, Buaran, Serpong, Tangerang Selatan, Banten\nEmail: ferrysetefanus@student.unpam.ac.id",
        size=9.5,
        align=WD_ALIGN_PARAGRAPH.CENTER,
        space_after=8,
    )

    # Abstrak (Bahasa Indonesia)
    add_paragraph(doc, "ABSTRAK", size=10, bold=True, align=WD_ALIGN_PARAGRAPH.CENTER, space_after=3)
    add_paragraph(
        doc,
        "Pertumbuhan data teks tidak terstruktur di media sosial menuntut sistem klasifikasi emosi otomatis yang akurat sekaligus efisien secara komputasi pada skala Big Data. Penelitian ini membandingkan kinerja dan efisiensi komputasi dua algoritma Machine Learning klasik berbasis TF-IDF—Logistic Regression dan Linear Support Vector Machine (LinearSVC)—dengan arsitektur Deep Learning Bidirectional Long Short-Term Memory (BiLSTM) pada korpus berskala besar Twitter Emotion (dair-ai/emotion, konfigurasi unsplit) yang memuat 416.809 tweet dalam enam kelas emosi (sadness, joy, love, anger, fear, surprise). Eksplorasi data mengungkap ketidakseimbangan kelas dengan rasio 9,42x antara kelas mayoritas (joy, 33,84%) dan minoritas (surprise, 3,59%), serta 22.295 teks unik (44.650 baris) yang memiliki label konflik. Pipeline preprocessing menghapus 686 duplikat persis dan 44.596 baris berlabel konflik guna mencegah label noise serta train–test data leakage, menyisakan 371.527 tweet unik bersih (retensi 89,14%) yang dibagi secara stratified 80/10/10 (297.221 latih, 37.153 validasi, 37.153 uji). Hasil evaluasi pada data uji menunjukkan BiLSTM mencapai kinerja tertinggi dengan Accuracy 98,88%, Macro F1-Score 0,9858, dan Weighted F1-Score 0,9888, mengungguli Linear SVM (Accuracy 97,21%, Macro F1 0,9651) dan Logistic Regression (Accuracy 96,64%, Macro F1 0,9575). Error analysis menunjukkan BiLSTM berhasil mengoreksi 643 kasus yang salah diprediksi kedua model TF-IDF akibat pergeseran sentimen kalimat. Namun, Linear SVM melatih 48,9x lebih cepat (26,49 detik vs 1.295,23 detik di CPU) dengan throughput inferensi ~3,79 juta tweet/detik (1.424x lebih cepat dari BiLSTM).",
        size=10,
        italic=False,
        space_after=3,
    )
    add_paragraph(
        doc,
        "Kata Kunci: Big Data, Klasifikasi Emosi, Natural Language Processing, TF-IDF, Linear SVM, BiLSTM.",
        size=10,
        bold=True,
        space_after=8,
    )

    # Abstract (English)
    add_paragraph(doc, "ABSTRACT", size=10, bold=True, align=WD_ALIGN_PARAGRAPH.CENTER, space_after=3)
    add_paragraph(
        doc,
        "The rapid growth of unstructured social media text requires automated emotion classification systems that are both accurate and computationally efficient at Big Data scale. This study compares the predictive performance and computational efficiency of two classical TF-IDF-based Machine Learning algorithms—Logistic Regression and Linear Support Vector Machine (LinearSVC)—against a Bidirectional Long Short-Term Memory (BiLSTM) Deep Learning architecture on the large-scale Twitter Emotion (dair-ai/emotion, unsplit) corpus comprising 416,809 tweets across six emotion classes (sadness, joy, love, anger, fear, surprise). Exploratory data analysis revealed severe class imbalance with a 9.42x ratio between the majority class (joy, 33.84%) and minority class (surprise, 3.59%), alongside 22,295 unique texts (44,650 rows) carrying conflicting labels. A defensive preprocessing pipeline removed 686 exact duplicates and 44,596 conflicting-label rows to eliminate label noise and train-test data leakage, yielding 371,527 clean unique tweets (89.14% retention) split via stratified sampling into 80% training (297,221), 10% validation (37,153), and 10% testing (37,153). Experimental results demonstrate that BiLSTM achieves the highest performance with 98.88% accuracy, 0.9858 Macro F1-score, and 0.9888 Weighted F1-score, outperforming Linear SVM (97.21% accuracy, 0.9651 Macro F1) and Logistic Regression (96.64% accuracy, 0.9575 Macro F1). Error analysis confirms that BiLSTM resolves 643 test cases misclassified by both TF-IDF models due to intra-sentence sentiment shifts. Conversely, Linear SVM trains 48.9x faster (26.49s vs 1,295.23s on CPU) and reaches an inference throughput of ~3.79 million tweets/second (1,424x faster than BiLSTM).",
        size=10,
        italic=True,
        space_after=3,
    )
    add_paragraph(
        doc,
        "Keywords: Big Data, Emotion Classification, Natural Language Processing, TF-IDF, Linear SVM, BiLSTM.",
        size=10,
        bold=True,
        italic=True,
        space_after=8,
    )

    # 1. PENDAHULUAN
    add_section_heading(doc, "1. PENDAHULUAN")
    add_paragraph(
        doc,
        "Ledakan volume data teks tidak terstruktur di media sosial seperti Twitter/X menghasilkan ratusan juta unggahan setiap hari yang merepresentasikan opini, sentimen, dan kondisi emosional publik secara real-time. Dalam ekosistem Big Data Analytics, kemampuan mengekstraksi sinyal emosi secara otomatis (emotion recognition) memiliki nilai strategis tinggi untuk pemantauan kesehatan mental masyarakat, analisis respons krisis, manajemen reputasi, hingga sistem rekomendasi berbasis konteks afektif.",
        first_line_indent=0.6,
    )
    add_paragraph(
        doc,
        "Namun demikian, klasifikasi emosi pada teks media sosial berskala ratusan ribu dokumen menghadapi tiga tantangan utama: (1) ketidakseimbangan kelas (class imbalance) yang tajam antara emosi dominan seperti joy dan sadness terhadap kelas minoritas seperti surprise; (2) ambiguitas dan konflik label (label noise) akibat pengumpulan data berbasis distant supervision menggunakan tagar [1]; serta (3) kompromi (trade-off) antara akurasi semantik dan efisiensi komputasi ketika memilih pendekatan Machine Learning klasik berbasis TF-IDF [2]–[4] dibandingkan Deep Learning sekuensial [5], [6].",
        first_line_indent=0.6,
    )
    add_paragraph(
        doc,
        "Penelitian ini melakukan kajian komparatif terukur pada skala Big Data menggunakan 416.809 tweet dataset dair-ai/emotion (unsplit) dengan kontribusi utama: (a) audit kualitas data dan visualisasi statis maupun interaktif; (b) pipeline preprocessing bebas data leakage melalui penghapusan duplikat persis dan resolusi konflik label sehingga menyisakan 371.527 tweet unik bersih; (c) evaluasi komparatif tiga model hibrida (Logistic Regression, Linear SVM, dan BiLSTM) dengan balanced class weights; serta (d) error analysis dan rekomendasi arsitektur berbasis trade-off throughput produksi.",
        first_line_indent=0.6,
    )

    # 2. METODE PENELITIAN
    add_section_heading(doc, "2. METODE PENELITIAN")
    add_paragraph(
        doc,
        "Alur penelitian terdiri atas lima tahapan berurutan: pengumpulan dan validasi dataset, eksplorasi data (EDA) dan visualisasi, preprocessing serta ekstraksi fitur, pemodelan dan evaluasi komparatif, serta interpretasi dan error analysis.",
        first_line_indent=0.6,
    )
    add_subsection_heading(doc, "2.1 Dataset dan Profiling Awal")
    add_paragraph(
        doc,
        "Dataset publik yang digunakan adalah dair-ai/emotion (konfigurasi unsplit) yang bersumber dari Hugging Face Datasets berdasarkan riset CARER oleh Saravia et al. [1]. Dataset berdimensi 416.809 baris dan 2 kolom (text bertipe string, label bertipe int64) dengan ukuran memori 44,93 MB serta nol missing values. Dataset mencakup enam kategori emosi dasar: sadness (0), joy (1), love (2), anger (3), fear (4), dan surprise (5).",
        first_line_indent=0.6,
    )
    add_subsection_heading(doc, "2.2 Preprocessing dan Rekayasa Fitur")
    add_paragraph(
        doc,
        f"Profiling teks mentah menunjukkan 0 kemunculan URL, @mention, #hashtag, angka, maupun karakter non-ASCII karena korpus CARER telah dinormalisasi. Meski demikian, ditemukan {prep_res['raw_profile']['conflict_analysis']['conflicting_unique_texts']:,} teks unik ({prep_res['raw_profile']['conflict_analysis']['total_rows_in_conflicts']:,} baris mentah) yang memiliki label emosi ganda—terbanyak pada pasangan joy vs love (10.119 teks) dan fear vs surprise (3.729 teks). Untuk mencegah label noise dan train–test data leakage, pipeline menghapus 686 duplikat persis serta 44.596 baris berlabel konflik, menyisakan {prep_res['cleaning_pipeline']['final_clean_unique_rows']:,} tweet unik bersih (retensi {prep_res['cleaning_pipeline']['retention_percentage']}%).",
        first_line_indent=0.6,
    )
    add_paragraph(
        doc,
        "Data bersih dibagi menggunakan stratified train-validation-test split (80/10/10, random_state=42) menjadi Train (297.221), Validation (37.153), dan Test (37.153). Untuk model Machine Learning klasik, ekstraksi fitur menggunakan TfidfVectorizer (ngram_range=(1, 2), max_features=25.000, min_df=5, sublinear_tf=True) yang di-fit hanya pada data Train sehingga menghasilkan matriks berukuran (297.221, 25.000). Untuk BiLSTM, kosakata dibangun dari data Train (min_freq=5, ukuran kosakata 19.212 token) dengan panjang sekuens max_len=64 yang mencakup lebih dari 95% distribusi panjang teks.",
        first_line_indent=0.6,
    )
    add_subsection_heading(doc, "2.3 Skenario Pemodelan dan Evaluasi")
    add_paragraph(
        doc,
        "Tiga model dibandingkan dengan pembobotan kelas seimbang (balanced) untuk mengatasi rasio imbalance 9,42x: (1) Logistic Regression (tuning C dalam {0,5; 1,0; 2,0}); (2) Linear SVM / LinearSVC (tuning C dalam {0,1; 0,5; 1,0}); dan (3) BiLSTM PyTorch [7] dengan arsitektur Embedding(19.212, 64), Dropout(0,3), Bidirectional LSTM(hidden=64), penggabungan Global Average dan Global Max Pooling (256 dimensi), serta Linear(256, 6) yang dilatih selama 4 epoch (batch_size=512, AdamW lr=2e-3, CrossEntropyLoss berbobot kelas). Evaluasi diukur pada data uji menggunakan Accuracy, Macro F1-Score, Weighted F1-Score, Confusion Matrix, serta waktu latih dan throughput inferensi.",
        first_line_indent=0.6,
    )

    # 3. HASIL DAN PEMBAHASAN
    add_section_heading(doc, "3. HASIL DAN PEMBAHASAN")
    add_subsection_heading(doc, "3.1 Hasil Eksplorasi Data (EDA) dan Visualisasi")
    add_paragraph(
        doc,
        "Hasil EDA memperlihatkan ketidakseimbangan kelas signifikan (joy 33,84% vs surprise 3,59%, rasio 9,42x) sebagaimana tampak pada Gambar 1. Analisis panjang teks (Gambar 2) menunjukkan rata-rata 18,49–20,82 kata per kelas dengan persentil ke-95 antara 40 hingga 43 kata, yang memvalidasi pemilihan max_len=64 pada BiLSTM. Pola kata dominan per kelas ditunjukkan melalui grafik Top-10 Unigram (Gambar 3) dan WordCloud (Gambar 4).",
        first_line_indent=0.6,
    )
    add_figure(doc, static_dir / "fig01_class_distribution.png", "Gambar 1. Distribusi 6 kelas emosi pada dataset Twitter Emotion (n = 416.809).", 4.8)
    add_figure(doc, static_dir / "fig02_text_length_distribution.png", "Gambar 2. Distribusi jumlah kata per kelas emosi dan histogram keseluruhan.", 5.3)
    add_figure(doc, static_dir / "fig03_top_ngrams_per_emotion.png", "Gambar 3. Sepuluh kata (unigram) paling dominan pada masing-masing kelas emosi.", 5.4)
    add_figure(doc, static_dir / "fig04_wordcloud_per_emotion.png", "Gambar 4. WordCloud istilah afektif pada enam kelas emosi.", 5.4)

    add_subsection_heading(doc, "3.2 Perbandingan Kinerja dan Efisiensi 3 Model")
    add_paragraph(
        doc,
        "Berdasarkan validasi, parameter terbaik adalah C=2,0 untuk Logistic Regression (Val Macro-F1 0,9589), C=1,0 untuk Linear SVM (Val Macro-F1 0,9682), dan epoch ke-4 untuk BiLSTM (Val Macro-F1 0,9861). Hasil evaluasi lengkap pada 37.153 data uji disajikan pada Tabel 1 dan Tabel 2, serta divisualisasikan pada Gambar 5 dan Gambar 6.",
        first_line_indent=0.6,
    )

    t1_rows = []
    for r, tr in zip(mod_res, interp_res["big_data_tradeoff"]):
        t1_rows.append([
            r["model_name"],
            f"{r['accuracy']*100:.2f}%",
            f"{r['f1_macro']:.4f}",
            f"{r['f1_weighted']:.4f}",
            f"{r['train_time_sec']:.2f} dtk",
            f"{r['inference_time_sec']:.4f} dtk",
            f"{tr['inference_throughput_tweets_per_sec']:,.1f}",
        ])
    add_styled_table(
        doc,
        "Tabel 1. Perbandingan Kinerja dan Efisiensi Komputasi pada Data Uji (n = 37.153)",
        ["Model", "Accuracy", "Macro F1", "Weighted F1", "Train", "Inferensi", "Throughput (/dtk)"],
        t1_rows,
    )

    emotions = ["sadness", "joy", "love", "anger", "fear", "surprise"]
    t2_rows = [
        [
            emo,
            f"{mod_res[0]['per_class_f1'][emo]:.4f}",
            f"{mod_res[1]['per_class_f1'][emo]:.4f}",
            f"{mod_res[2]['per_class_f1'][emo]:.4f}",
        ]
        for emo in emotions
    ]
    add_styled_table(
        doc,
        "Tabel 2. Perbandingan F1-Score per Kelas Emosi pada Data Uji",
        ["Kelas Emosi", "Logistic Regression", "Linear SVM", "BiLSTM (PyTorch)"],
        t2_rows,
    )

    add_figure(doc, static_dir / "fig05_model_comparison_metrics.png", "Gambar 5. Perbandingan Accuracy, Macro F1-Score, dan Weighted F1-Score ketiga model.", 5.0)
    add_figure(doc, static_dir / "fig06_confusion_matrices.png", "Gambar 6. Normalized Confusion Matrix Logistic Regression, Linear SVM, dan BiLSTM.", 5.5)

    add_subsection_heading(doc, "3.3 Interpretasi Fitur, Error Analysis, dan Rekomendasi Big Data")
    add_paragraph(
        doc,
        "Ekstraksi koefisien Linear SVM (Gambar 7) menunjukkan model TF-IDF mengandalkan kata kunci afektif eksplisit (misalnya 'overwhelmed' berbobot 5,442 untuk kelas surprise). Pada 37.153 data uji, jumlah kesalahan prediksi Logistic Regression tercatat 1.247 (3,36%), Linear SVM 1.035 (2,79%), dan BiLSTM hanya 416 (1,12%). Menariknya, BiLSTM berhasil memprediksi benar pada 643 kasus di mana kedua model TF-IDF salah. Sebagai contoh pada kalimat 'i was totally ashamed but two hours and much aching of arms and shoulders later the job is done and i feel extremely virtuous' (aktual: joy), kedua model TF-IDF terjebak kata negatif awal ('ashamed', 'aching') sehingga memprediksi sadness, sedangkan BiLSTM membaca konteks hingga klausa akhir ('extremely virtuous') dan memprediksi joy dengan tepat.",
        first_line_indent=0.6,
    )
    add_paragraph(
        doc,
        "Kesalahan tersisa pada BiLSTM didominasi pasangan joy -> anger (81 kasus), sadness -> anger (80 kasus), fear -> anger (52 kasus), dan fear -> surprise (26 kasus) seperti terlihat pada Gambar 8, umumnya pada fragmen kalimat pendek tanpa kata emosi eksplisit atau kata polisemi. Dari aspek Big Data, Linear SVM melatih 48,9x lebih cepat (26,49 dtk vs 1.295,23 dtk) dan melakukan inferensi 1.424x lebih cepat (~3,79 juta tweet/detik). Oleh karena itu, BiLSTM direkomendasikan pada infrastruktur GPU ketika akurasi dan deteksi kelas minoritas menjadi prioritas utama, sedangkan Linear SVM atau arsitektur two-stage cascade direkomendasikan untuk pipeline streaming real-time berlatensi rendah di CPU.",
        first_line_indent=0.6,
    )
    add_figure(doc, static_dir / "fig07_top_tfidf_features_linearsvc.png", "Gambar 7. Sepuluh fitur TF-IDF paling berpengaruh per kelas emosi pada Linear SVM.", 5.4)
    add_figure(doc, static_dir / "fig08_error_pairs_comparison.png", "Gambar 8. Enam pasangan kesalahan prediksi terbanyak pada Linear SVM dan BiLSTM.", 5.4)

    # 4. KESIMPULAN
    add_section_heading(doc, "4. KESIMPULAN")
    add_paragraph(
        doc,
        "Penelitian ini membuktikan bahwa pembersihan konflik label dan penerapan class weighting pada korpus berskala besar (371.527 tweet unik bersih) menghasilkan kinerja klasifikasi emosi yang sangat tinggi. BiLSTM (PyTorch) meraih performa terbaik dengan Accuracy 98,88%, Macro F1-Score 0,9858, dan recall 100% pada kelas love, sedangkan Linear SVM (TF-IDF) memberikan efisiensi komputasi tertinggi untuk skenario Big Data real-time (Accuracy 97,21%, throughput ~3,79 juta tweet/detik). Penelitian lanjutan disarankan menguji fine-tuning model Transformer (DistilBERT/RoBERTa) pada GPU serta formulasi multi-label classification untuk menangani kalimat dengan emosi ganda.",
        first_line_indent=0.6,
    )

    # DAFTAR PUSTAKA
    add_section_heading(doc, "DAFTAR PUSTAKA")
    refs = [
        "[1] E. Saravia, H.-C. T. Liu, Y.-H. Huang, J. Wu, and Y.-S. Chen, \"CARER: Contextualized Affect Representations for Emotion Recognition,\" in Proc. 2018 Conf. Empirical Methods in Natural Language Processing (EMNLP), Brussels, Belgium, 2018, pp. 3687–3697, doi: 10.18653/v1/D18-1404.",
        "[2] G. Salton and C. Buckley, \"Term-weighting approaches in automatic text retrieval,\" Information Processing & Management, vol. 24, no. 5, pp. 513–523, 1988.",
        "[3] C. Cortes and V. Vapnik, \"Support-vector networks,\" Machine Learning, vol. 20, no. 3, pp. 273–297, 1995.",
        "[4] F. Pedregosa et al., \"Scikit-learn: Machine Learning in Python,\" Journal of Machine Learning Research, vol. 12, pp. 2825–2830, 2011.",
        "[5] S. Hochreiter and J. Schmidhuber, \"Long Short-Term Memory,\" Neural Computation, vol. 9, no. 8, pp. 1735–1780, 1997.",
        "[6] A. Graves, S. Fernández, and J. Schmidhuber, \"Bidirectional LSTM networks for improved phoneme classification and recognition,\" in Int. Conf. Artificial Neural Networks (ICANN), 2005, pp. 799–804.",
        "[7] A. Paszke et al., \"PyTorch: An Imperative Style, High-Performance Deep Learning Library,\" in Advances in Neural Information Processing Systems (NeurIPS), vol. 32, 2019, pp. 8024–8035.",
    ]
    for ref in refs:
        add_paragraph(doc, ref, size=10, align=WD_ALIGN_PARAGRAPH.LEFT, space_after=3)

    doc.save(str(out_docx))
    print(f"[INFO] File Word (.docx) sesuai format JIUP UNPAM berhasil dibuat: {out_docx}")


if __name__ == "__main__":
    main()
