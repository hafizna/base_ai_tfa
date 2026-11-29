# Pembaruan aturan berbasis kasus dan bukti

Tahap lokal 12 Oktober 2026 melanjutkan pemisahan konteks listrik, operasi proteksi, dan hipotesis penyebab. Aturan penyebab dapat berkembang bersama contoh lapangan; aturan konteks tidak otomatis menjadi label penyebab atau mengubah bobot model.

## Temuan rekaman nyata

- **Lomanis–Kesugihan:** pembaca mempertahankan tiga interval gangguan terkait proteksi. Interval kedua mulai sekitar 1487 ms, sebelum kontak B kembali sekitar 1630 ms. Interval ketiga berdekatan dengan reclose dan TOR. Pembacaan incident dari rekaman penuh maupun dua pembagian capture menghasilkan tiga interval dan pemulihan gagal/SOTF yang konsisten. Pembagian sintetis ini merupakan regresi pembaca, bukan tambahan kejadian independen. Interpretasi fisik impuls ketiga masih perlu review; jumlah tiga tidak dijadikan target training terkonfirmasi.
- **Fitur episode pertama Lomanis:** pemilihan kanal sebelumnya dipengaruhi transien C pada episode berikutnya. Fitur sekarang dibatasi pada jendela dan fasa gangguan pertama: arus B sekitar 8050 A, bukan sekitar 436 A pada kanal C. Trip tiga pole berikutnya tidak mengubah tipe trip pertama yang single pole.
- **Majalaya:** tegangan A pulih sekitar 1788,5 ms; arus A baru kembali sekitar 3914,8 ms. Ketiadaan arus tidak membuktikan PMT terbuka. Pemulihan tegangan, kembalinya arus beban, dan kontak PMT ditampilkan sebagai bukti berbeda. Tidak ada kesimpulan operasi ujung jauh tanpa bukti. Status AR di fitur/ringkasan mengikuti kronologi yang sama dengan panel konteks.
- **Kadipaten:** satu interval waveform dapat mulai sedikit sebelum perubahan kontak dan sudah mencakup SOTF. SOTF di dalam interval terukur tidak menambah episode baru. Review dua episode dipertahankan tanpa mengubah label agar cocok dengan kode.

Kasus di atas tidak memastikan POHON, PETIR, ataupun PERALATAN. Model lama masih menempatkan PETIR teratas pada Lomanis dan Majalaya; skor tersebut bukan validasi akurasi fisik. SHA-256 bobot model tetap `a6c3e8ed7b4141c445a5f7886d8f5822ae8a3ba1f6db96e2ded0e1b0a74c7893`.

## Mekanisme pembaruan rutin

`config/cause_rule_catalog.json` mencatat lima aturan yang tersedia: scope, batas interpretasi, dan rujukan kasus. `config/cause_rule_cases.json` menyediakan sepuluh kontrak perilaku sintetis, termasuk kontrol negatif. Kontrak tersebut menguji implementasi, bukan akurasi penyebab pada populasi.

Setiap prediksi menyimpan `meta.rule_audit`: versi `v3.scope-audit-2026-10`, fingerprint kode aturan, semua aturan yang cocok, scope, bukti, dan aturan terpilih. Konteks dan hipotesis diagnostik tetap tersedia bersama. Skor aturan adalah heuristik, bukan probabilitas model yang terkalibrasi; aturan diagnostik tidak membuat skor seragam palsu untuk kelas lain.

Saat bukti baru tersedia:

1. Daftarkan identitas raw/incident dan sumber konfirmasi. Pisahkan koreksi konteks dari penyebab lapangan; nama folder dan hasil reclose bukan ground truth penyebab.
2. Tentukan pengukuran, kanal, interval, dan batas aturan. Sertakan kasus yang mendukung serta kasus serupa yang seharusnya tidak memicu aturan.
3. Perbarui implementasi, katalog, kontrak, dan versi. Jalankan audit aturan dan regresi rekaman penuh/capture. Jangan menganggap katalog JSON sebagai mesin eksekusi aturan otomatis.
4. Ekstrak ulang dataset setelah fingerprint pipeline berubah. Gunakan kelompok kejadian yang sama untuk cause dan context agar salinan raw atau variasi CFG tidak bocor ke validasi.
5. Evaluasi penyebab hanya pada label lapangan yang cukup. Pertahankan tujuh kelas dan baseline; perubahan aturan maupun anotasi tidak otomatis mempromosikan model.

```powershell
python -m models.audit_cause_rules
python -m models.context_training --build --dataset data/training-runs/episode-evaluation/context-reviewed.jsonl --out data/training-runs/episode-evaluation/context-candidate.pkl
```

## Batas evaluasi

Anotasi konteks lokal bertambah menjadi sepuluh rekaman. Dukungan task tidak selalu sepuluh: label yang belum diverifikasi tidak diisi. POTT masih satu kelompok dan PUTT dua; jalur trip baru accelerated. Kandidat konteks tidak mengungguli baseline aturan pada evaluasi kecil ini sehingga tidak dipromosikan. Ini bukan pengukuran akurasi penyebab tujuh kelas. Dukungan penyebab PERALATAN dan konfirmasi fisik independen masih perlu ditambah.

Artefak evaluasi lokal berada di `data/training-runs/episode-evaluation/`; bukti dua kasus, PDF, dan pemeriksaan Chromium di `tmp/extended-context/`. Kedua lokasi diabaikan Git. Perubahan ini belum di-commit atau di-deploy.

Validasi akhir: 461 tes backend dan 50 tes frontend lulus; build produksi berhasil. Dua tes backend yang memerlukan fixture COMTRADE eksternal yang tidak tersedia dikecualikan. Audit sepuluh kontrak aturan lulus. Chromium headless memeriksa kedua workspace tanpa error JavaScript; PDF kedua kasus dirender untuk pemeriksaan visual. Baseline konteks pada sampel yang berlabel mencapai F1-macro 1,0; kandidat episode 0,4, pemulihan/urutan 0,3, dan SOTF 0,5714. Angka sampel kecil ini tidak menunjukkan akurasi populasi.
