# Student Social Profile Segmentation Using Clustering

Proyek UTS Machine Learning (Milestone 1). Proyek ini mengelompokkan profil siswa di jaringan sosial berdasarkan minat yang tercatat, tanpa label (unsupervised learning).

## Anggota

| Nama | NIM |
|---|---|
| Michael Andreas Tjendra | 231111210 |
| Diky Diwa Suwanto | 231110760 |
| Enjel Boyzest Saragih | 231111169 |

## Ringkasan masalah

Dataset berisi 15.000 profil siswa dengan 36 fitur minat (jumlah kemunculan kata kunci) dan 4 atribut profil (`gradyear`, `gender`, `age`, `NumberOffriends`). Fitur minat dipakai untuk membentuk klaster. Atribut profil hanya dipakai untuk menjelaskan hasil, bukan sebagai input clustering.

Tujuan Milestone 1:

1. Memahami struktur, kualitas, dan sparsity data.
2. Menyiapkan dua representasi fitur: `log1p` + standardisasi, dan biner.
3. Menjalankan baseline dan beberapa kandidat model, lalu membandingkannya secara konsisten.
4. Menafsirkan karakteristik klaster dengan atribut profil.

## Dataset

Sumber: [Students Social Network Profile Clustering (Kaggle)](https://www.kaggle.com/datasets/zabihullah18/students-social-network-profile-clustering)

File yang dipakai: `data/Clustering_Marketing.csv`. Di Kaggle, file ini bernama `03_Clustering_Marketing.csv`, dan notebook mengenali kedua nama itu. Periksa lisensi dan ketentuan berbagi dataset di halaman Kaggle sebelum menyebarkan ulang CSV.

## Struktur folder

```text
.
├── data/
│   └── Clustering_Marketing.csv
├── notebooks/
│   ├── eda_data_understanding.ipynb         # M1: EDA dan pemahaman data
│   ├── data_preparation.ipynb               # M1: preprocessing dan feature engineering
│   ├── model_development.ipynb              # M1: baseline, kandidat model, evaluasi, profil klaster
│   └── milestone_2/
│       └── m2_model_exploration.ipynb       # M2: model tambahan, tuning, uji kestabilan ARI
├── outputs/
│   ├── EDA/                                 # M1: tabel EDA (CSV)
│   │   └── figures/                         # M1: gambar EDA
│   ├── preprocessing/                       # M1: data hasil preprocessing dan scaler
│   ├── figures/                             # M1: gambar preprocessing dan modeling
│   ├── tables/                              # M1: tabel hasil eksperimen (CSV)
│   ├── models/                              # M1: model tersimpan (.joblib)
│   └── milestone_2/                         # M2: seluruh artefak eksperimen Milestone 2
│       ├── tables/                          # M2: tabel tuning, perbandingan, ARI, profil k=2..5
│       ├── figures/                         # M2: grafik BIC/AIC, HDBSCAN, ARI, perbandingan, heatmap
│       └── models/                          # M2: model terbaik sementara M2 (.joblib)
├── reports/                                 # laporan UTS & Milestone (.pdf)
├── requirements.txt
├── requirements-lock.txt
└── README.md
```

## Cara menjalankan

1. Buat dan aktifkan virtual environment, lalu pasang paket:

   ```bash
   python -m venv .venv
   # Windows (PowerShell): .\.venv\Scripts\Activate.ps1
   # macOS / Linux:        source .venv/bin/activate
   python -m pip install --upgrade pip
   python -m pip install -r requirements.txt
   ```

   `requirements.txt` memakai rentang versi. Untuk lingkungan yang sama persis dengan pengujian, pakai `requirements-lock.txt`.

2. Letakkan dataset di `data/Clustering_Marketing.csv`.
3. Buka notebook dari folder `notebooks/` (pilih kernel dari `.venv`), lalu jalankan **Restart Kernel and Run All** secara berurutan:
   1. `eda_data_understanding.ipynb` (Milestone 1)
   2. `data_preparation.ipynb` (Milestone 1)
   3. `model_development.ipynb` (Milestone 1)
   4. `milestone_2/m2_model_exploration.ipynb` (Milestone 2)

   Urutan ini wajib karena `model_development` dan `milestone_2/m2_model_exploration` membaca hasil `data_preparation` dari `outputs/preprocessing/`.

Semua keluaran tersimpan di folder `outputs/`. Notebook mencari folder proyek dan dataset secara otomatis, jadi bisa dijalankan dari folder `notebooks/`, dari folder induknya, atau di Colab dan Kaggle (taruh dataset di folder kerja atau tambahkan sebagai Input di Kaggle).

## Hasil awal

Baseline adalah K-Means pada representasi `log1p`-scaled dengan k=2. Profil tanpa minat tercatat (1.238 profil, 8,25%) dipisah sebagai Segmen 0 sebelum clustering. Perbandingan dilakukan pada sampel 2.500 profil aktif:

| Model | Peran | Klaster | Noise | Silhouette | Davies-Bouldin | Calinski-Harabasz | Klaster terkecil |
|---|---|---:|---:|---:|---:|---:|---:|
| K-Means (log1p-scaled) | Baseline | 2 | 0% | 0,3025 | 3,2524 | 157,2216 | 14,48% |
| K-Means (biner) | Kandidat | 2 | 0% | 0,1652 | 4,0514 | 127,1706 | 29,64% |
| Agglomerative Ward | Kandidat | 2 | 0% | 0,4493 | 1,9042 | 99,9252 | 2,12% |
| DBSCAN (eps=1,37, min_samples=10) | Kandidat | 14 | 88,00% | 0,6268* | 0,5828* | 109,0548* | 3,67%* |
| Gaussian Mixture (diagonal) | Kandidat | 2 | 0% | 0,2402 | 3,9331 | 117,9022 | 18,72% |

*DBSCAN dihitung hanya pada 300 inlier dari 2.500 profil, sehingga skornya tidak sebanding dengan model lain.

K-Means (log1p-scaled, k=2) menjadi kandidat terbaik sementara, bukan model final. Pembagian k=2 terutama memisahkan profil dengan minat sedikit dari profil dengan minat banyak (korelasi 0,63 dengan total minat). Analisis k=3 sampai 5 menunjukkan kelompok topik kecil (3% sampai 6% profil) yang belum diuji kestabilannya.

## Hasil Milestone 2

Milestone 2 (`notebooks/milestone_2/m2_model_exploration.ipynb`) mengevaluasi ulang seluruh model pada **13.762 profil aktif**, menambahkan dua algoritma kandidat baru (**Bisecting K-Means** dan **HDBSCAN**), melakukan *hyperparameter tuning* terbatas, serta mengukur kestabilan partisi menggunakan *Adjusted Rand Index* (5 seed & 5 subsampel 80%) dan bias keaktifan (`eta_sq_total_interests`):

| Model | Konfigurasi | Klaster (Noise) | Min Clust | Silhouette | Davies-Bouldin | Calinski-Harabasz | Seed ARI | Subsample ARI | Eta² Minat |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **K-Means** | `k=2, n_init=20` | 2 (0%) | 15,94% | **0,2944** | 3,3849 | **847,88** | 0,9907 | 0,9646 | 0,3943 |
| **K-Means** | `k=4, n_init=20` | 4 (0%) | 3,01% | 0,1884 | 3,3852 | 605,07 | 0,9444 | 0,9449 | 0,4608 |
| **Bisecting K-Means** | `k=2, largest_cluster` | 2 (0%) | 16,28% | 0,2915 | 3,4021 | 847,86 | 0,9832 | 0,9640 | 0,3919 |
| **Bisecting K-Means** | `k=3, largest_cluster` | 3 (0%) | 2,42% | 0,1957 | 2,8861 | 610,04 | 0,6903 | 0,7764 | 0,3963 |
| **Gaussian Mixture** | `k=2, cov=diag` | 2 (0%) | 19,26% | 0,2337 | 4,1176 | 598,22 | **1,0000** | **0,9960** | **0,1688** |
| **HDBSCAN** | `mcs=30, ms=5` | 46 (57,32%) | 0,51% | 0,1946* | 1,0811* | 222,17* | — | — | 0,3913 |
| **DBSCAN** | `eps=2,5, ms=5` | 45 (51,16%) | 0,07% | 0,1361* | 1,4636* | 83,09* | — | — | 0,0368 |

*\*Dihitung hanya pada profil inlier.*

**Temuan kunci Milestone 2:**
- `K-Means (k=2, n_init=20)` tetap unggul secara metrik geometris, namun masih bias pada volume aktivitas (`Eta² = 0,3943`).
- Pada uji kestabilan ARI, **`K-Means k=4`** jauh lebih stabil (`Seed ARI = 0,9444`; `Subsample ARI = 0,9449`) dibanding `k=3` (`Subsample ARI = 0,6228`) dan `k=5` (`ARI ~0,77`), serta berhasil memisahkan segmen `kissed-sex-drugs-hair` (5,54%) dan `marching-band` (3,01%).
- `HDBSCAN` menekan *noise* dibanding DBSCAN tetapi tetap menyisakan 57,32%–66,17% *noise*, membuktikan data 36D *sparse* tidak membentuk pulau kepadatan terpisah. Akar masalah ada pada representasi fitur, sehingga menjadi fokus **Milestone 3**.

## Artefak penting

| Berkas | Isi |
|---|---|
| `outputs/tables/model_comparison.csv` | Perbandingan baseline dan kandidat |
| `outputs/tables/k_selection_metrics.csv` | Pemilihan k untuk K-Means |
| `outputs/tables/k_sensitivity_profiles.csv` | Profil klaster pada k=3 sampai 5 |
| `outputs/tables/cluster_profile_summary.csv` | Profil segmen model sementara |
| `outputs/tables/cluster_gender_profile.csv` | Komposisi gender per segmen |
| `outputs/tables/clustered_student_profiles.csv` | Label klaster tiap profil |
| `outputs/tables/preprocessing_summary.csv` | Ringkasan preprocessing |
| `outputs/models/best_clustering_model.joblib` | Model K-Means sementara beserta metadata |
| `outputs/milestone_2/tables/m2_model_comparison.csv` | Perbandingan final model Milestone 2 pada 13.762 profil aktif |
| `outputs/milestone_2/tables/m2_stability_ari.csv` | Uji kestabilan ARI antar seed & antar subsampel 80% (`k=2..5`) |
| `outputs/milestone_2/tables/m2_tuning_results.csv` | Seluruh hasil tuning 57 konfigurasi lintas 6 algoritma |
| `outputs/milestone_2/models/m2_best_model.joblib` | Model benchmark resmi Milestone 2 (`KMeans k=2, n_init=20`) |
| `reports/Milestone_2_Report.md` | Laporan lengkap Milestone 2 (Markdown; konversi ke DOCX via `reports/build_m2_docx.py`) |

## Catatan dan batasan

- Dataset tidak punya ID siswa. Pola minat yang sama belum tentu berarti data ganda, sehingga baris duplikat tidak dihapus.
- Profil dengan semua fitur minat nol berarti tidak ada minat yang tercatat pada 36 fitur itu, bukan bukti bahwa siswa tidak punya minat.
- Sekitar 19,5% usia diimputasi dengan median angkatan, jadi perbedaan usia antar klaster tidak boleh dianggap temuan kuat.
- Metrik masih internal dan dihitung pada subsampel. Uji kestabilan segmen belum dilakukan.
- Segmen bersifat agregat dan tidak boleh dipakai untuk keputusan tentang individu.

## Rencana setelah UTS

1. Uji kestabilan segmen dengan Adjusted Rand Index antar seed dan antar subsampel.
2. Laporkan metrik model final pada seluruh 13.762 profil aktif.
3. Perdalam analisis k=3 sampai 5 (kestabilan kelompok kecil dan penamaan segmen).
4. Tuning terbatas: jumlah inisialisasi K-Means, `eps` DBSCAN, jenis kovarians GMM, linkage hierarkis.
5. Bandingkan hasil dengan dan tanpa baris duplikat.
6. Uji kepekaan terhadap imputasi usia.
7. Validasi domain atas profil segmen dan analisis kesalahan.
8. Uji representasi yang menghilangkan efek total minat per profil (misalnya normalisasi baris atau jarak cosine pada data biner).
9. Pilih model final, lalu siapkan presentasi dan tanya jawab.
