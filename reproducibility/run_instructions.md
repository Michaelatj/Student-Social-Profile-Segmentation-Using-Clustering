# Instruksi menjalankan
1. Python 3.13 (atau 3.11+), `pip install -r requirements.txt` (versi tepat: requirements-lock.txt).
2. Letakkan CSV dataset di `data/Clustering_Marketing.csv`.
3. Jalankan notebook berurutan dari folder notebooks:
   `eda_data_understanding` -> `data_preparation` -> `model_development` (M1) -> `milestone_2/m2_model_exploration` -> `milestone_3/m3_feature_engineering_selection` -> `milestone_4/m4_advanced_models` -> `milestone_5/m5_diagnostic_analysis` -> `milestone_6/m6_tuning_model_selection` -> `milestone_7/m7_final_evaluation_interpretation`.
4. M7 membutuhkan keluaran M6 (m6_best_config.json, m6_test_index.npy, m6_final_centers.npy).
Waktu fit di tabel bergantung mesin; metrik lain harus sama untuk random_state yang sama.
