# Dataset Description

## Sumber dan Struktur

- **Nama Dataset:** Students Social Network Profile Clustering (Kaggle, `zabihullah18`)
- **Berkas Lokal:** `data/Clustering_Marketing.csv`
- **Ukuran:** **15.000 profil siswa**, **40 kolom**:
  - **36 fitur minat:** jumlah kemunculan kata kunci (bilangan bulat non-negatif).
  - **4 atribut profil:** `gradyear`, `gender`, `age`, `NumberOffriends` — **tidak dipakai sebagai input clustering** (hanya untuk profiling/interpretasi segmen guna mencegah *demographic leakage*).

## Karakteristik dan Kualitas Data

- **Angkatan kelulusan (`gradyear`):** terdiri dari **empat angkatan (2006–2009)** yang terdistribusi merata:
  - `2006`: 3.761 profil (`25,07%`)
  - `2007`: 3.737 profil (`24,91%`)
  - `2008`: 3.789 profil (`25,26%`)
  - `2009`: 3.713 profil (`24,75%`)
- **Distribusi gender:** `F` sebanyak 11.057 (`73,71%`), `M` sebanyak 2.606 (`17,37%`), dan *missing* sebanyak 1.337 (`8,91%`). Diisi `"Unknown"` untuk interpretasi.
- **Kualitas `age`:** 2.496 nilai kosong (`16,64%`), ditambah 276 teks non-numerik (tanggal) dan 153 nilai di luar rentang 13–25 tahun. Dibersihkan dan diimputasi median hanya untuk profiling.
- **Sparsity dan kemiringan:** `87,80%` sel fitur minat bernilai nol; seluruh 36 fitur miring ke kanan (`|skewness| > 2`).
- **Profil tanpa minat (*all-zero*):** **1.238 profil (`8,25%`)** bernilai nol pada seluruh 36 fitur minat. Dipisahkan sebagai kelompok tersendiri sehingga clustering dijalankan pada **13.762 profil aktif**.
- **Baris duplikat:** 266 baris duplikat penuh (`1,77%`), `91,8%` di antaranya merupakan profil *all-zero* (terselesaikan lewat pemisahan profil tanpa minat).
- **Prevalensi fitur:** paling umum `music` (`48,40%` profil aktif); paling jarang `bible` (`1,67%` profil aktif).
- **Bias keaktifan awal:** pada representasi `log1p + StandardScaler`, panjang vektor profil berkorelasi `0,84` dengan total minat sehingga mendorong normalisasi baris L2 pada Exp B1/B2/D.

## Pengelompokan 6 Domain Semantik (Exp B2)

| Domain | Jumlah Kata | Fitur Minat |
|---|---|---|
| `dom_sports` | 10 | `basketball`, `football`, `soccer`, `softball`, `volleyball`, `swimming`, `cheerleading`, `baseball`, `tennis`, `sports` |
| `dom_appearance` | 8 | `cute`, `sex`, `sexy`, `hot`, `kissed`, `hair`, `dress`, `blonde` |
| `dom_music` | 5 | `dance`, `band`, `marching`, `music`, `rock` |
| `dom_shopping` | 5 | `mall`, `shopping`, `clothes`, `hollister`, `abercrombie` |
| `dom_religion` | 4 | `god`, `church`, `jesus`, `bible` |
| `dom_risk` | 4 | `die`, `death`, `drunk`, `drugs` |
