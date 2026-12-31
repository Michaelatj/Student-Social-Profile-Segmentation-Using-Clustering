# Segmentasi Profil Siswa pada Jaringan Sosial Menggunakan Clustering

Proyek Machine Learning, kelas **IF-A Pagi**, kelompok **A16**, Universitas Mikroskil (2026).  
**Anggota:** Michael Andreas Tjendra (231111210), Diky Diwa Suwanto (231110760), Enjel Boyzest Saragih (231111169).  
**Project ID:** `A16`  
**Repository:** https://github.com/Michaelatj/Student-Social-Profile-Segmentation-Using-Clustering

## Hasil singkat

- **Model akhir:** `K-Means` pada **Exp B2** (rata-rata `log1p` per 6 domain semantik + normalisasi L2 per baris), `k=6`, `n_init=20`, `init="k-means++"`, `random_state=42`.
- **Evaluasi:** Silhouette data uji `0,326` (data pengembangan `0,328`); Davies-Bouldin `1,052`; bias keaktifan `eta² = 0,014` (turun dari `0,394` pada baseline Exp A).
- **Enam segmen aktif (13.762 profil):** Musik dan band (`27,2%`), Religi (`19,5%`), Belanja dan merek (`17,6%`), Penampilan dan romantis (`12,5%`), Risiko (`12,3%`), dan Olahraga (`11,0%`); ditambah `1.238` profil tanpa minat (`8,25%`) di luar model.
- **Laporan akhir resmi:** [`Laporan_UAS.pdf`](Laporan_UAS.pdf) / [`reports/final_report/Laporan_Akhir_Final_Project.pdf`](reports/final_report/Laporan_Akhir_Final_Project.pdf) (beserta `.docx`).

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
├── Laporan_UAS.pdf
│
├── docs/
│   ├── project_overview.md
│   ├── problem_formulation.md
│   ├── dataset_description.md
│   └── references.md
│
├── data/
│   ├── README.md
│   ├── Clustering_Marketing.csv
│   ├── raw/
│   ├── processed/
│   └── external/
│
├── notebooks/
│   ├── 01_data_understanding.ipynb
│   ├── 02_eda.ipynb
│   ├── 03_preprocessing.ipynb
│   ├── 04_baseline_model.ipynb
│   ├── 05_candidate_models.ipynb
│   ├── 06_advanced_experiments.ipynb
│   ├── 07_hyperparameter_tuning.ipynb
│   ├── 08_model_comparison.ipynb
│   ├── 09_final_model_evaluation.ipynb
│   ├── eda_data_understanding.ipynb      # sumber asli utuh
│   ├── data_preparation.ipynb            # sumber asli utuh
│   ├── model_development.ipynb           # sumber asli utuh (M1)
│   └── milestone_2/ .. milestone_7/      # sumber asli utuh per milestone
│
├── src/
│   ├── __init__.py
│   ├── data_preprocessing.py
│   ├── feature_engineering.py
│   ├── feature_selection.py
│   ├── models.py
│   ├── evaluation.py
│   └── visualization.py
│
├── experiments/
│   ├── baseline/
│   ├── candidate_models/
│   ├── feature_experiments/
│   ├── hyperparameter_tuning/
│   └── model_comparison/
│
├── results/
│   ├── figures/
│   ├── tables/
│   ├── evaluation/
│   └── error_analysis/
│
├── models/
│   ├── final_model/
│   └── model_config.json
│
├── outputs/                              # keluaran penuh per milestone (utuh)
│
├── reports/
│   ├── M2/
│   ├── M3/
│   ├── M4/
│   ├── M5/
│   ├── M6/
│   ├── M7/
│   └── final_report/
│
└── reproducibility/
    ├── environment.txt
    ├── random_state.md
    ├── experiment_config.json
    └── run_instructions.md
```

## Pemetaan Template Tugas ke Repositori Ini

| Template tugas | File di repository ini | Sumber asli (tetap dipertahankan) |
|---|---|---|
| `01_data_understanding.ipynb` | `notebooks/01_data_understanding.ipynb` | `notebooks/eda_data_understanding.ipynb` (Bag. 1–5) |
| `02_eda.ipynb` | `notebooks/02_eda.ipynb` | `notebooks/eda_data_understanding.ipynb` (Bag. 6–10) |
| `03_preprocessing.ipynb` | `notebooks/03_preprocessing.ipynb` | `notebooks/data_preparation.ipynb` |
| `04_baseline_model.ipynb` | `notebooks/04_baseline_model.ipynb` | `notebooks/model_development.ipynb` (M1) |
| `05_candidate_models.ipynb` | `notebooks/05_candidate_models.ipynb` | `notebooks/milestone_2/m2_model_exploration.ipynb` |
| `06_advanced_experiments.ipynb` | `notebooks/06_advanced_experiments.ipynb` | `notebooks/milestone_4/m4_advanced_models.ipynb` (+ M3 & M5) |
| `07_hyperparameter_tuning.ipynb` | `notebooks/07_hyperparameter_tuning.ipynb` | `notebooks/milestone_6/m6_tuning_model_selection.ipynb` (Bag. 1–6) |
| `08_model_comparison.ipynb` | `notebooks/08_model_comparison.ipynb` | `notebooks/milestone_6/m6_tuning_model_selection.ipynb` (Bag. 7–9) |
| `09_final_model_evaluation.ipynb` | `notebooks/09_final_model_evaluation.ipynb` | `notebooks/milestone_7/m7_final_evaluation_interpretation.ipynb` |

## Catatan

- **Tidak ada file atau folder lama yang dihapus.** Seluruh notebook asli per milestone, keluaran lengkap di `outputs/`, dan laporan lama tetap tersimpan utuh.
- Notebook bersifat **mandiri** (tidak mengimpor langsung dari `src/`) agar mudah dijalankan ulang secara terisolasi.
- Data hasil praproses berukuran besar disimpan di `outputs/preprocessing/` (dirujuk di `data/processed/README.md`) untuk menghindari duplikasi file >10 MB.
- Waktu *fit* pada tabel eksperimen bergantung pada mesin.
