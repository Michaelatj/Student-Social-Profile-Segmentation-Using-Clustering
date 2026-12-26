# Segmentasi Profil Siswa pada Jaringan Sosial Menggunakan Clustering
Proyek Machine Learning, kelas IF-A Pagi, kelompok A16, Universitas Mikroskil.
Anggota: Michael Andreas Tjendra (231111210), Diky Diwa Suwanto (231110760), Enjel Boyzest Saragih (231111169).
Project ID: A16

Repository: https://github.com/Michaelatj/Student-Social-Profile-Segmentation-Using-Clustering

## Hasil singkat
Model akhir: K-Means pada Exp B2 (rata-rata log1p per 6 domain minat + normalisasi L2), k=6, n_init=20. Silhouette data uji 0,326 (data pengembangan 0,328). Enam segmen: musik dan band, religi, belanja dan merek, penampilan dan romantis, risiko, olahraga. Laporan akhir: `reports/final_report/`.

## Cara menjalankan
Lihat `reproducibility/run_instructions.md`. Dependensi: `requirements.txt` (versi tepat di `requirements-lock.txt`).

## Pemetaan struktur tugas ke repository ini
Notebook tidak diganti nama agar jalur file dan urutan eksekusi tetap benar; tabel berikut menunjukkan padanannya.
| Template tugas | Di repository ini |
|---|---|
| 01_data_understanding, 02_eda | `notebooks/eda_data_understanding.ipynb` |
| 03_preprocessing | `notebooks/data_preparation.ipynb` |
| 04_baseline_model | `notebooks/model_development.ipynb` (M1) |
| 05_candidate_models | `notebooks/milestone_2/m2_model_exploration.ipynb` |
| 06_advanced_experiments | `notebooks/milestone_3/...` (fitur), `milestone_4/...` (lanjutan), `milestone_5/...` (diagnosis) |
| 07_hyperparameter_tuning, 08_model_comparison | `notebooks/milestone_6/m6_tuning_model_selection.ipynb` |
| 09_final_model_evaluation | `notebooks/milestone_7/m7_final_evaluation_interpretation.ipynb` |
| experiments/, results/ | keluaran notebook ada di `outputs/milestone_N/{tables,figures,models}` dan `outputs/preprocessing`, `outputs/EDA` |
| models/ | `models/model_config.json`; pusat klaster di `outputs/milestone_6/models/` |
| src/ | `feature_engineering.py` dan `evaluation.py` berisi transformasi dan metrik yang sama dengan notebook; file lain placeholder karena logikanya ada di notebook |
| reports/ | `reports/M2` sampai `M7`, `final_report` |
| reproducibility/ | environment, random state, konfigurasi, instruksi |

## Catatan
- Notebook bersifat mandiri (tidak mengimpor dari `src/`).
- Waktu fit pada tabel bergantung mesin.
