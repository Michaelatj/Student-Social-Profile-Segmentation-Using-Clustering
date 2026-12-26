# Project Overview

## Identitas Proyek

- **Project ID:** A16
- **Judul:** Segmentasi Profil Siswa pada Jaringan Sosial Menggunakan Clustering
- **Mata Kuliah / Kelas:** Machine Learning / IF-A Pagi
- **Kelompok:** A16
- **Institusi:** Program Studi S-1 Teknik Informatika, Fakultas Informatika, Universitas Mikroskil, Medan (2026)
- **Dataset:** Students Social Network Profile Clustering (Kaggle, `zabihullah18`) — 15.000 profil, 40 kolom
- **Repository GitHub:** https://github.com/Michaelatj/Student-Social-Profile-Segmentation-Using-Clustering

## Anggota dan Kontribusi

| Anggota | NIM | Peran | Kontribusi Utama |
|---|---|---|---|
| Enjel Boyzest Saragih | 231111169 | Data & Feature Engineering | EDA, preprocessing, rekayasa fitur (M2–M3) |
| Michael Andreas Tjendra | 231111210 | Modelling & Tuning | Model lanjutan, diagnosis, tuning, pemilihan model (M4–M6) |
| Diky Diwa Suwanto | 231110760 | Evaluasi & Dokumentasi | Evaluasi data uji, interpretasi, analisis kesalahan, repositori (M7) |

## Ringkasan Hasil Akhir

- **Model akhir:** `K-Means` pada representasi **Exp B2** (rata-rata `log1p` per 6 domain semantik lalu normalisasi L2 per baris), `k=6`, `n_init=20`, `init="k-means++"`, `random_state=42`.
- **Performa:** Silhouette data uji `0,326` (data pengembangan `0,328`); Davies-Bouldin `1,052` (dev `1,054`); stabilitas seed ARI ≥ `0,999`; bias keaktifan rendah (`eta² = 0,014` pada data uji vs `0,394` pada baseline Exp A).
- **Enam segmen aktif (13.762 profil):** Musik dan band (`27,2%`), Religi (`19,5%`), Belanja dan merek (`17,6%`), Penampilan dan romantis (`12,5%`), Risiko (`12,3%`), dan Olahraga (`11,0%`), ditambah **1.238 profil tanpa minat** (`8,25%` dari 15.000 profil) sebagai kelompok terpisah di luar model.
- **Temuan utama:** representasi fitur jauh lebih menentukan daripada kompleksitas algoritma; TF-IDF, SVD(15), NMF, dan GMM diagonal tidak melampaui K-Means pada Exp B2 secara keseluruhan.
