# Processed Data

Seluruh artefak hasil praproses disimpan di `outputs/preprocessing/` untuk menghindari duplikasi file berukuran besar (>10 MB) di dalam repositori:

- `outputs/preprocessing/student_profiles_clean.csv` — data profil yang telah dibersihkan (15.000 baris).
- `outputs/preprocessing/profiles_active.csv` — 13.762 profil aktif yang dipakai untuk clustering.
- `outputs/preprocessing/profiles_all_zero.csv` — 1.238 profil tanpa minat (*all-zero*, 8,25%).
- `outputs/preprocessing/X_interest_raw.csv` — 36 fitur minat mentah.
- `outputs/preprocessing/X_active_log1p_scaled.csv` / `X_full_log1p_scaled.csv` — representasi `log1p + StandardScaler` (Exp A).
- `outputs/preprocessing/X_active_binary.csv` / `X_full_binary.csv` — representasi biner.
- `outputs/preprocessing/scaler_active.joblib` / `scaler_full.joblib` — objek `StandardScaler`.

Fitur hasil rekayasa `Exp B2` (6 domain semantik + normalisasi L2) tersimpan di `outputs/milestone_3/features/X_m3_exp_B2_domains_6d.csv`.
