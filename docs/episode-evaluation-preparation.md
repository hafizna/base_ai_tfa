# Persiapan dan evaluasi awal konteks — 12 Oktober 2026

Tahap persiapan data menghasilkan antrean review independen dan dua anotasi konteks tambahan. Kandidat konteks sudah dapat dibandingkan dengan aturan pada sebagian task; promosi belum layak. Model penyebab tujuh kelas belum dilatih ulang.

## Audit korpus dan pemisahan bukti

493 baris inventory menghasilkan 462 raw unik yang tersedia dan 300 kelompok berdasarkan alias direktori incident/hash DAT; tiga sumber tidak tersedia. Kelompok ini merupakan hasil penggabungan otomatis, bukan konfirmasi independensi fisik seluruh korpus. Identitas CFG/DAT digunakan untuk deduplikasi; alias incident dan DAT identik juga disatukan sebelum menghitung dukungan atau membagi fold. Raw yang diupload ulang/capture yang disalin tidak menjadi kejadian independen tambahan. Empat kandidat gagal dibaca saat penyusunan antrean dan dicatat terpisah; antrean akhir berisi 20 kandidat yang berhasil dibaca.

`python -m models.evaluation_readiness --with-evidence --limit 20` menghasilkan:

- `data/training-runs/episode-evaluation/readiness.json`: cakupan dan kekurangan kelompok per target;
- `review-queue.csv` / `review-queue.json`: 20 kandidat dari kelompok berbeda;
- `review-evidence.jsonl`: konteks, signature, dan edge kanal dari pembaca produksi;
- `review-template.jsonl`: draft dengan confidence UNKNOWN, cause kosong, dan inclusion false. Draft tidak otomatis menjadi label.

Kolom CSV lama, RX, fault count, dan nama folder hanya dipakai untuk memilih kandidat. Pembacaan file berhasil juga tidak menjamin kanal/scaling/timing sudah benar. Anotasi konteks tidak dijadikan ground truth penyebab fisik.

Jumlah kelompok menurut **label folder sementara**, sebelum validasi kualitas/cause: PETIR 232, LAYANG 31, POHON 4, HEWAN 6, BENDA_ASING 15, KONDUKTOR 11, PERALATAN 1. Ini bukan dukungan tujuh kelas yang sudah terverifikasi. File anotasi konteks lokal tidak memiliki target cause yang telah direview; audit ini tidak mengakses feedback archive produksi.

## Dua anotasi yang ditambahkan

| Kejadian independen | Bukti yang direview | Target terbatas pada rekaman |
|---|---|---|
| Kadipaten–Arjawinangun 2, 9 April 2022 | Dua burst arus terpisah dead time; Any/All Pole Dead reset 4.826,40/4.824,74 ms, arus gangguan kembali, SOTF/TOR Trip 4.834,73 ms, lalu pole-dead aktif lagi 4.884,71/4.888,04 ms | Reclose gagal, dua episode, SOTF setelah close |
| Indobharat–Kosambi Baru, 6 April 2022 | Trip 1.626,02 ms; Any/All Pole Dead reset 6.800,61 ms; arus tiga fasa kembali dan bertahan tanpa fault/trip/SOTF baru sampai 8.014,57 ms | Reclose berhasil selama ~1.214 ms yang teramati, satu episode |

Waveform dan edge digital diperiksa secara terpisah; grafik lokal ada di `tmp/independent-context-review/`. Dua target CONFIRMED ditambahkan pada `config/context_annotations.jsonl`. Total sekarang delapan rekaman beranotasi konteks. Folder KONDUKTOR/PETIR kedua kasus tidak dikonfirmasi sebagai penyebab oleh review ini.

Kandidat Lomanis belum diberi label segmentasi: waveform menunjukkan beberapa burst dan impulse, sementara pembaca mengeluarkan dua episode. Majalaya 24 April 2024 juga ditahan karena reset status pole-dead mendahului kembalinya arus jauh dalam rekaman. Menyalin kesimpulan pembaca sebagai ground truth akan menyembunyikan persoalan ini.

Review tambahan 17 raw dengan hint Z2+receive tidak menemukan POTT independen baru yang layak dianotasi. Banyak yang sebenarnya Z1, mempunyai jalur/kanal yang berbeda, atau tidak memiliki bukti cukup. Majenang yang sudah direview tetap satu kelompok POTT; Parakan tetap tidak membuktikan izin distance karena Receive DEF berbeda dari Receive distance.

## Hasil evaluasi awal

Dataset konteks dibangun ulang dengan grouping yang sama seperti cause CV. Delapan rekaman mencakup lima rekaman untuk task pemulihan/episode/SOTF dan tiga untuk task skema/jalur trip. Split per incident, daftar kelompok train/test, dan prediksi out-of-fold disimpan agar hasil dapat diaudit.

| Task | Kelompok independen per outcome | F1-macro kandidat | Baseline aturan | Gate |
|---|---|---|---|---|
| Jumlah episode | 1 episode: 3; 2 episode: 2 | 0,375 | 1,000 | Ditolak |
| Hasil pemulihan | berhasil: 3; gagal: 2 | 0,286 | 1,000 | Ditolak |
| Kelas urutan | berhasil: 3; reclose/refault/SOTF: 2 | 0,286 | 1,000 | Ditolak |
| SOTF setelah close | false: 3; true: 2 | 0,375 | 1,000 | Ditolak |
| Skema | PUTT: 2; POTT: 1 | Belum valid untuk CV | — | Kurang grup POTT |
| Jalur trip | accelerated: 3; outcome lain: 0 | Belum valid untuk CV | — | Kurang variasi outcome |

Angka ini berasal dari sampel review kecil dan terarah, bukan estimasi akurasi populasi. Dua kelompok per outcome hanya batas awal kelayakan split. Pada fold kecil LightGBM tidak mengungguli pembaca/aturan, sehingga tidak ada bobot kandidat yang disimpan/promosikan.

Kandidat ini memakai **fitur konteks terukur**, bukan classifier baru yang mengenali penyebab dari signature antar episode. Signature tersedia sebagai bukti/dataset; evaluasi classifier penyebab tetap membutuhkan label lapangan dan dukungan tujuh kelas yang memadai, termasuk kejadian PERALATAN lain.

## Perbaikan pada pipeline

- Filter cause training kini mempertahankan rekaman yang hanya memicu rule konteks. Rule cause/measurement tetap dapat mengecualikan rekaman. Perilaku ini konsisten dengan inferensi produksi.
- Dataset konteks memakai penggabungan alias incident dan DAT identik yang sama dengan cause dataset, sehingga perubahan CFG/salinan folder tidak membentuk grup baru palsu.
- Fingerprint mencakup aturan dan pembaca fitur konteks. Dataset lama harus diekstrak ulang setelah perubahan tersebut; perubahan reader di tengah ekstraksi juga menolak hasil.
- Evaluasi menyimpan dukungan grup, fold, target, serta prediksi aturan/kandidat per rekaman. Tidak ada penyesuaian skor untuk memaksakan promosi.

Mengulang:

```powershell
python -m models.evaluation_readiness --with-evidence --limit 20
python -m models.context_training --build --dataset data/training-runs/episode-evaluation/context-reviewed.jsonl --out data/training-runs/episode-evaluation/context-candidate.pkl
```

Laporan lengkap: `data/training-runs/episode-evaluation/context-candidate.evaluation.json`. SHA-256 model penyebab aktif tetap `a6c3e8ed7b4141c445a5f7886d8f5822ae8a3ba1f6db96e2ded0e1b0a74c7893`. Perubahan tahap ini masih lokal; produksi memakai release sebelumnya.

Langkah selanjutnya adalah menambah kejadian POTT independen dan label lapangan PERALATAN, serta menyelesaikan mapping/segmentasi kandidat yang ditahan. Evaluasi ulang harus menguji tambahan data yang lebih beragam sebelum membahas promosi.

Validasi kode: 450 tes backend lulus; dua tes integrasi yang membutuhkan fixture COMTRADE eksternal yang tidak tersedia dikeluarkan dari run. Model aktif tidak berubah, dan tidak ada upload, commit, atau deployment pada tahap ini.
# Pembaruan lanjutan

Review kini mencakup sepuluh anotasi konteks. Temuan Lomanis, Majalaya, koreksi penghitungan Kadipaten, serta mekanisme versi/audit aturan dijelaskan di [rule-case-evolution.md](rule-case-evolution.md). Angka delapan rekaman di bawah merupakan hasil tahap sebelumnya; laporan evaluasi JSON dibangun ulang menggunakan pipeline terbaru.

