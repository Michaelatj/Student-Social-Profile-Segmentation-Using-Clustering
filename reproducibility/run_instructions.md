# Instruksi Menjalankan Eksperimen

1. Gunakan Python 3.13 (atau 3.11+/3.12), lalu pasang dependensi:
   `pip install -r requirements.txt` (versi tepat: `pip install -r requirements-lock.txt`).
2. Pastikan berkas dataset tersedia di `data/Clustering_Marketing.csv`.
3. Anda dapat menjalankan proyek dengan salah satu dari dua urutan berikut (keduanya menghasilkan artefak yang sama):

   **A. Urutan sesuai template tugas (`notebooks/`):**
   `01_data_understanding` -> `02_eda` -> `03_preprocessing` -> `04_baseline_model` -> `05_candidate_models` -> `milestone_3/m3_feature_engineering_selection` -> `06_advanced_experiments` -> `milestone_5/m5_diagnostic_analysis` -> `07_hyperparameter_tuning` -> `08_model_comparison` -> `09_final_model_evaluation`.

   **B. Urutan asli per milestone (`notebooks/`):**
   `eda_data_understanding` -> `data_preparation` -> `model_development` (M1) -> `milestone_2/m2_model_exploration` -> `milestone_3/m3_feature_engineering_selection` -> `milestone_4/m4_advanced_models` -> `milestone_5/m5_diagnostic_analysis` -> `milestone_6/m6_tuning_model_selection` -> `milestone_7/m7_final_evaluation_interpretation`.

4. `09_final_model_evaluation` (M7) membutuhkan keluaran M6 (`m6_best_config.json`, `m6_test_index.npy`, `m6_final_centers.npy`). `08_model_comparison` memuat tabel tuning `outputs/milestone_6/tables/m6_tuning_all_configs.csv`.

Catatan: waktu *fit* bergantung pada mesin; seluruh metrik lain identik untuk `random_state=42`.
