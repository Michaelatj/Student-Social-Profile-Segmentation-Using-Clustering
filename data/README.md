# Data

Dataset: **Students Social Network Profile Clustering** (Kaggle, `zabihullah18`), berisi **15.000 profil siswa** dan **40 kolom** (36 fitur minat bertipe hitungan kata kunci non-negatif serta 4 atribut profil: `gradyear`, `gender`, `age`, `NumberOffriends`).

## Lokasi berkas di repository ini

- `data/Clustering_Marketing.csv`: berkas dataset asli yang digunakan oleh seluruh notebook (dipertahankan di lokasi ini agar jalur file pada notebook dan `reproducibility/run_instructions.md` tetap konsisten).
- `data/raw/`: folder placeholder sesuai template tugas; lihat `data/raw/README.md`.
- `data/processed/`: folder keterangan data hasil praproses. File CSV hasil preprocessing berukuran besar (termasuk matriks `X_active_log1p_scaled.csv` > 10 MB) disimpan di `outputs/preprocessing/` agar tidak menduplikasi berkas di repositori.
- `data/external/`: tidak digunakan (proyek ini tidak memakai data eksternal).

## Catatan penting

- Sebanyak **1.238 profil tanpa minat** (*all-zero*, 8,25%) dipisahkan pada tahap praproses sehingga clustering dijalankan pada **13.762 profil aktif**.
- Keempat atribut profil (`gradyear`, `gender`, `age`, `NumberOffriends`) **tidak digunakan sebagai input clustering** guna mencegah *demographic leakage*; hanya dipakai untuk interpretasi segmen.
