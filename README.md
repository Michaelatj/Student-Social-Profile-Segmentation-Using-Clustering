# Segmentasi Profil Siswa pada Jaringan Sosial Menggunakan Clustering

Proyek Machine Learning, kelas **IF-A Pagi**, kelompok **A16**, Universitas Mikroskil (2026).  
**Anggota:** Michael Andreas Tjendra (231111210), Diky Diwa Suwanto (231110760), Enjel Boyzest Saragih (231111169).  
**Project ID:** `A16`  
**Repository:** https://github.com/Michaelatj/Student-Social-Profile-Segmentation-Using-Clustering

## Hasil singkat

- **Model akhir:** `K-Means` pada **Exp B2** (rata-rata `log1p` per 6 domain semantik + normalisasi L2 per baris), `k=6`, `n_init=20`, `init="k-means++"`, `random_state=42`.
- **Evaluasi:** Silhouette data uji `0,326` (data pengembangan `0,328`); Davies-Bouldin `1,052`; bias keaktifan `eta² = 0,014` (turun dari `0,394` pada baseline Exp A).
- **Enam segmen aktif (13.762 profil):** Musik dan band (`27,2%`), Religi (`19,5%`), Belanja dan merek (`17,6%`), Penampilan dan romantis (`12,5%`), Risiko (`12,3%`), dan Olahraga (`11,0%`); ditambah `1.238` profil tanpa minat (`8,25%`) di luar model.
- **Laporan akhir resmi:** [`reports/final_report/Laporan_Akhir_Final_Project.pdf`](reports/final_report/Laporan_Akhir_Final_Project.pdf).

## Cara menjalankan

Lihat [`reproducibility/run_instructions.md`](reproducibility/run_instructions.md).  
Dependensi: `requirements.txt` (rentang versi) dan `requirements-lock.txt` (versi tepat).

## Struktur Repositori

```text
Student-Social-Profile-Segmentation-Using-Clustering/
├── README.md
├── requirements.txt
├── requirements-lock.txt
├── .gitignore
├── docs/                           # Dokumentasi proyek, masalah, dataset, referensi
│   ├── project_overview.md
│   ├── problem_formulation.md
│   ├── dataset_description.md
│   └── references.md
├── data/                           # Dataset utama + penjelasan subfolder
│   ├── Clustering_Marketing.csv
│   ├── README.md
│   ├── raw/README.md
│   ├── processed/README.md
│   └── external/README.md
├── notebooks/                      # Notebook mandiri (urutan eksekusi M1–M7)
│   ├── eda_data_understanding.ipynb
│   ├── data_preparation.ipynb
│   ├── model_development.ipynb
│   ├── milestone_2/m2_model_exploration.ipynb
│   ├── milestone_3/m3_feature_engineering_selection.ipynb
│   ├── milestone_4/m4_advanced_models.ipynb
│   ├── milestone_5/m5_diagnostic_analysis.ipynb
│   ├── milestone_6/m6_tuning_model_selection.ipynb
│   └── milestone_7/m7_final_evaluation_interpretation.ipynb
├── src/                            # Modul Python reusable yang selaras dengan notebook
│   ├── __init__.py
│   ├── data_preprocessing.py
│   ├── feature_engineering.py
│   ├── feature_selection.py
│   ├── models.py
│   ├── evaluation.py
│   └── visualization.py
├── experiments/                    # Ringkasan artefak CSV/JSON eksperimen per tahap
│   ├── baseline/
│   ├── candidate_models/
│   ├── feature_experiments/
│   ├── hyperparameter_tuning/
│   └── model_comparison/
├── results/                        # Grafik & tabel hasil utama proyek
│   ├── figures/
│   ├── tables/
│   ├── evaluation/
│   └── error_analysis/
├── models/                         # Konfigurasi & artefak model akhir
│   ├── model_config.json
│   └── final_model/
│       ├── README.md
│       ├── m6_best_config.json
│       ├── m6_final_centers.npy
│       └── m6_test_index.npy
├── outputs/                        # Keluaran mentah lengkap per notebook/milestone
├── reports/                        # Laporan UTS, M2–M7, dan final_report
│   ├── M2/ ... M7/
│   └── final_report/
└── reproducibility/                # Lingkungan, random state, config, instruksi run
    ├── environment.txt
    ├── random_state.md
    ├── experiment_config.json
    └── run_instructions.md
```

## Pemetaan template tugas ke repository ini

| Template tugas | Di repository ini |
|---|---|
| `01_data_understanding`, `02_eda` | `notebooks/eda_data_understanding.ipynb` |
| `03_preprocessing` | `notebooks/data_preparation.ipynb` |
| `04_baseline_model` | `notebooks/model_development.ipynb` (M1) |
| `05_candidate_models` | `notebooks/milestone_2/m2_model_exploration.ipynb` |
| `06_advanced_experiments` | `notebooks/milestone_3/` (fitur), `milestone_4/` (lanjutan), `milestone_5/` (diagnosis) |
| `07_hyperparameter_tuning`, `08_model_comparison` | `notebooks/milestone_6/m6_tuning_model_selection.ipynb` |
| `09_final_model_evaluation` | `notebooks/milestone_7/m7_final_evaluation_interpretation.ipynb` |
| `experiments/` | Terisi salinan ringkasan eksperimen dari `outputs/` (`baseline/`, `candidate_models/`, `feature_experiments/`, `hyperparameter_tuning/`, `model_comparison/`) |
| `results/` | Terisi grafik & tabel utama dari `outputs/` (`figures/`, `tables/`, `evaluation/`, `error_analysis/`) |
| `models/` | `models/model_config.json` serta artefak final di `models/final_model/` |
| `src/` | Seluruh modul terisi (`data_preprocessing.py`, `feature_engineering.py`, `feature_selection.py`, `models.py`, `evaluation.py`, `visualization.py`) |
| `reports/` | `reports/M2` sampai `M7`, `UTS_Machine_Learning.pdf`, dan `reports/final_report/` |
| `reproducibility/` | `environment.txt`, `random_state.md`, `experiment_config.json`, `run_instructions.md` |

## Catatan

- Nama file di `notebooks/` dipertahankan per milestone agar jalur file dan urutan eksekusi tetap stabil.
- Notebook bersifat **mandiri** (tidak mengimpor langsung dari `src/`) agar dapat dijalankan ulang secara terisolasi.
- Keluaran penuh tiap milestone tetap tersimpan utuh di `outputs/`, sedangkan `experiments/`, `results/`, dan `models/final_model/` memuat salinan terkurasi sesuai struktur template tugas.
- Data hasil praproses berukuran besar disimpan di `outputs/preprocessing/` (dijelaskan di `data/processed/README.md`) untuk menghindari duplikasi file >10 MB.
- Waktu *fit* pada tabel eksperimen bergantung pada mesin.
