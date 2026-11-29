# Baseline classifier penyebab, 30 November 2026

Pengukuran ini menjadi titik awal track kualitas model. Label berasal dari nama folder (`label_source=folder`), bukan ground truth yang sudah dikonfirmasi.

## Dataset

- Dibangun ulang dari `raw_data` UIT JBT (8 UPT) dengan reader `main` per #51.
- 838 file berlabel, 795 rekaman unik, 739 baris terpakai. 56 dikeluarkan: 34 tanpa tanda gangguan, 22 gagal di-parse.
- 688 baris lolos `eligible_rows`, dari 396 kelompok kejadian.
- Komposisi: PETIR 476, LAYANG 80, HEWAN 48, BENDA_ASING 37, KONDUKTOR 33, POHON 10, PERALATAN 4.
- Kelompok kejadian per kelas: PETIR 299, LAYANG 38, BENDA_ASING 17, HEWAN 15, KONDUKTOR 13, POHON 6, PERALATAN 1. PERALATAN tidak dapat dievaluasi.

## Estimator aktif dilatih ulang, 5-fold StratifiedGroupKFold per kejadian

| Ukuran | Nilai |
| --- | --- |
| Akurasi | 0,695 |
| Akurasi selalu PETIR | 0,692 |
| F1-macro | 0,231 |
| Recall non-PETIR | 0,354 |
| Prediksi dengan confidence mentah ≥ 0,92 | 82% |
| Akurasi pada prediksi tersebut | 0,757 |
| Expected calibration error | 0,254 |

Recall per kelas: PETIR 0,92, LAYANG 0,41, POHON 0,10, HEWAN 0,06, KONDUKTOR 0,06, BENDA_ASING 0,00. HEWAN dan BENDA_ASING hampir seluruhnya terbaca PETIR.

## Model aktif apa adanya pada data yang tidak pernah dilihat

Held-out: 150 rekaman yang tidak ada di `data/features/labeled_features.csv` dan tidak satu kelompok kejadian dengan rekaman di sana (96 dikeluarkan karena satu kejadian).

| Ukuran | Nilai |
| --- | --- |
| Akurasi | 0,673 |
| Akurasi selalu PETIR | 0,713 |
| F1-macro | 0,158 |
| Recall HEWAN, KONDUKTOR, BENDA_ASING, POHON | 0,00 |

## Kalibrasi

Temperature scaling di-fit dengan meminimalkan log loss pada set held-out, cross-fitting 3-fold per kejadian.

| | T = 1,5 (sebelumnya) | T = 3,7 (hasil fit) |
| --- | --- | --- |
| Expected calibration error | 0,217 | 0,126 |
| Prediksi dengan confidence ≥ 0,92 | 67% | 3% |

T per fold: 3,61, 4,29, 3,28. Platt scaling sklearn tidak dipakai karena PERALATAN tidak ada di set held-out dan datanya terlalu sedikit untuk tujuh parameter per kelas.

## Kesimpulan

Kalibrasi membuat confidence lebih jujur, tetapi tidak menambah kemampuan membedakan kelas. Model belum lebih baik daripada selalu menebak PETIR. Langkah berikutnya ada di luar kalibrasi: bentuk masalah bertingkat, kualitas label, dan sumber bukti tambahan.
