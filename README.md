# SER Paper 3 — Speaker-Invariant Temporal Attention Network

Kode eksperimen Paper 3: pengenalan emosi dari ucapan (RAVDESS, 8 emosi) dengan spektrogram
multi-channel (Mel, MFCC, CQT, Chroma + CLAHE dan unsharp masking), backbone ResNet50V2, dan tiga
perubahan dibanding Paper 2:

1. **BiGRU yang membaca waktu.** Fitur conv4 ResNet50V2 (14 × 14) dirata-rata pada sumbu frekuensi,
   sehingga BiGRU membaca 14 langkah waktu, lalu *attention pooling* memilih bagian ucapan yang penting.
   (Paper 2: 49 posisi 7 × 7 diratakan, campuran frekuensi dan waktu, memakai state akhir BiGRU.)
2. **Multi-task arousal/valensi** sebagai tugas tambahan.
3. **Speaker-adversarial training** agar embedding tidak menyimpan identitas aktor. Default-nya
   *domain confusion*: diskriminator aktor dilatih pada embedding yang di-stop-gradient, sedangkan encoder
   dilatih agar prediksi diskriminator mendekati seragam. Gradient reversal klasik tetap tersedia
   (`--adv-mode grl`), tetapi pada uji awal ia hanya membuat diskriminator salah (akurasi aktor di bawah
   peluang) tanpa membuang informasi aktor.

Evaluasi utama: **cross-validation per aktor (6 fold, 4 aktor uji per fold)**, jadi aktor uji tidak pernah
dilihat saat training.

| Kondisi | Isi |
|---|---|
| P0 | Baseline Paper 2 (spatial BiGRU) dengan protokol yang sama |
| P1 | BiGRU temporal + attention |
| P2 | P1 + multi-task |
| P3 | P2 + speaker-adversarial (usulan) |
| P4 | P1 + speaker-adversarial (opsional, memisahkan efek) |
| P5 | Kontrol: BiGRU temporal + attention pada conv5 (7 langkah) |
| P6 | Kontrol: BiGRU spasial seperti P0 tetapi pada conv4 (196 posisi) |
| P7 | BiGRU temporal + attention pada conv3 (28 langkah waktu) |

## File

| File | Fungsi |
|---|---|
| `config.py` | Path, parameter spektrogram/DIP, pemetaan arousal/valensi, pembagian fold aktor |
| `p3_data.py` | Memakai ulang spektrogram DIP Paper 2 (atau membuatnya dari .wav) dan menyimpan cache uint8 |
| `p3_model.py` | Arsitektur P0–P4, gradient reversal layer, attention pooling, SE block |
| `p3_train.py` | Training dua fase + evaluasi per fold/seed; run yang sudah ada dilewati |
| `p3_report.py` | Tabel mean ± SD lintas fold, Wilcoxon dan McNemar, confusion matrix, grafik attention |
| `p3_analyze.py` | t-SNE embedding dan silhouette (emosi vs aktor) |
| `Paper3_SER_Colab.ipynb` | Notebook Google Colab untuk menjalankan semuanya |

## Menjalankan di Google Colab

Buka `Paper3_SER_Colab.ipynb` di Colab, pilih GPU (T4 atau A100), lalu jalankan sel berurutan.
Data dan hasil disimpan di `MyDrive/SER_Paper3`. Kalau `MyDrive/SER_Advanced/enhanced_spectrograms`
dari Paper 2 sudah lengkap (5.760 PNG), spektrogram itu dipakai ulang.

## Menjalankan di komputer lain

```bash
pip install -r requirements.txt
export SER3_BASE=/path/ke/folder_kerja        # berisi ravdess_data/ dengan 1.440 file .wav
python p3_data.py
python p3_train.py --exp CV --conds P0 P1 P2 P3 --seeds 42
python p3_report.py --exp CV
```

Dataset: RAVDESS (Livingstone & Russo, 2018), https://zenodo.org/records/1188976, lisensi CC BY-NC-SA 4.0.
