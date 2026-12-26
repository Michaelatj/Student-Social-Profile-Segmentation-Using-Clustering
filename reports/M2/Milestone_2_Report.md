# LAPORAN MILESTONE 2
## SEGMENTASI PROFIL SISWA PADA JARINGAN SOSIAL MENGGUNAKAN CLUSTERING

**Mata Kuliah:** Machine Learning  
**Program Studi:** S-1 Teknik Informatika, Fakultas Informatika  
**Institusi:** Universitas Mikroskil, Medan (2026)  

**Tim Penyusun:**
- Michael Andreas Tjendra (231111210)
- Diky Diwa Suwanto (231110760)
- Enjel Boyzest Saragih (231111169)

**Repository GitHub:** https://github.com/Michaelatj/Student-Social-Profile-Segmentation-Using-Clustering

---

## 1. Project Overview

Proyek ini membangun segmentasi profil siswa pada jaringan sosial berbasis *unsupervised learning* (clustering) karena dataset tidak memiliki label kebenaran (*ground-truth labels*). Dataset bersumber dari Kaggle (*Students Social Network Profile Clustering*, `data/Clustering_Marketing.csv`) yang memuat **15.000 profil siswa** dengan **40 kolom**:
- **36 fitur minat** (*count* kemunculan kata kunci non-negatif) yang mencakup kategori olahraga, penampilan/romantis, musik, belanja/merek, religi, dan morbid/berisiko.
- **4 atribut profil** (`gradyear`, `gender`, `age`, `NumberOffriends`) yang **tidak dipakai sebagai input clustering** guna mencegah *demographic leakage* dan ketimpangan skala; keempat atribut ini hanya dipakai setelah klaster terbentuk untuk menafsirkan karakteristik segmen.

Pada tahap *preprocessing* Milestone 1, sebanyak **1.238 profil *all-zero*** (8,25% dari 15.000 profil, seluruh 36 fitur minat bernilai nol) dipisahkan lebih awal sebagai **Segmen 0** (*"No recorded interests"*). Pemodelan clustering dijalankan pada **13.762 profil aktif** menggunakan representasi `log1p` + `StandardScaler` (`outputs/preprocessing/X_active_log1p_scaled.csv`) untuk menekan kemiringan ekstrem distribusi tanpa membuang data.

Tujuan utama **Milestone 2 (Pertemuan 09)** adalah:
1. Mengevaluasi ulang model baseline Milestone 1 pada **seluruh 13.762 profil aktif** (menutup keterbatasan evaluasi subsampel sebelumnya).
2. Mengimplementasikan minimal satu model kandidat tambahan yang relevan dengan karakteristik data *sparse* 36 dimensi—dalam eksperimen ini ditambahkan dua algoritma sekaligus, yaitu **`BisectingKMeans`** dan **`HDBSCAN`**.
3. Melakukan *hyperparameter tuning* terbatas pada model baseline dan kandidat.
4. Menguji kestabilan partisi klaster menggunakan **Adjusted Rand Index (ARI)** antar *random seed* dan antar subsampel, serta mengukur sejauh mana klaster dipengaruhi oleh volume total minat siswa.

---

## 2. Review of Initial Experiments

Pada Milestone 1 (UTS), lima konfigurasi model dibandingkan pada subsampel deterministik **2.500 profil aktif**:
- **Baseline: K-Means (`log1p-scaled`, `k=2`)** mencapai Silhouette `0,3025`, Davies-Bouldin `3,2524`, Calinski-Harabasz `157,2216`, dan ukuran klaster terkecil `14,48%`.
- **K-Means (biner, `k=2`)** memperoleh Silhouette lebih rendah (`0,1652`, DBI `4,0514`, CH `127,1706`) saat dievaluasi pada ruang `log1p-scaled`.
- **Agglomerative Ward (`k=2`)** mencatat Silhouette `0,4493` dan DBI `1,9042`, namun ukuran klaster terkecilnya hanya `2,12%`, Calinski-Harabasz lebih rendah (`99,9252`), serta tidak mendukung prediksi langsung untuk profil baru.
- **DBSCAN (`eps=1,37`, `min_samples=10`)** menandai `88,00%` profil (2.200 dari 2.500) sebagai *noise*, sehingga metrik Silhouette (`0,6268*`) hanya merepresentasikan 300 *inlier* yang sangat rapat dan tidak mewakili populasi.
- **Gaussian Mixture (`diag`, `k=2`)** memperoleh Silhouette `0,2402`, DBI `3,9331`, dan CH `117,9022`.

Meskipun `K-Means (log1p-scaled, k=2)` dipilih sebagai kandidat terbaik sementara pada Milestone 1, tinjauan ulang mengidentifikasi **empat kelemahan utama** yang perlu diselesaikan pada Milestone 2:
1. **Evaluasi terbatas pada subsampel 2.500 profil**: Metrik performa pada seluruh 13.762 profil aktif belum dilaporkan.
2. **Belum ada uji kestabilan klaster**: Konsistensi penugasan klaster terhadap perubahan *random seed* maupun variasi subsampel belum diukur.
3. **Bias tingkat keaktifan pada `k=2`**: Pembagian dua klaster berkorelasi sekitar `0,63` dengan total minat per profil—artinya klaster `k=2` terutama memisahkan siswa yang menulis sedikit minat dari siswa yang menulis banyak minat, bukan memisahkan jenis topiknya.
4. **Kegagalan model berbasis kepadatan tunggal dan belum terujinya `k=3..5`**: DBSCAN gagal karena memakai satu ambang `eps` global pada ruang 36 dimensi yang sangat *sparse* (`87,80%` nol), sementara kelompok topik kecil yang mulai tampak pada `k=3..5` (3%–6%) belum diuji kestabilannya.

---

## 3. Model Development Strategy

Untuk mengatasi kelemahan Milestone 1 secara terarah tanpa mengubah representasi fitur (yang menjadi fokus khusus Milestone 3), strategi pengembangan model pada Milestone 2 dirancang sebagai berikut:

1. **Penambahan Dua Model Kandidat yang Kontras**:
   - **Bisecting K-Means (`BisectingKMeans`)**: Pendekatan hierarkis divisif yang memecah klaster secara bertahap dari atas ke bawah. Algoritma ini relevan untuk menguji apakah pemecahan berulang mampu mengungkap sub-klaster topik spesifik pada `k=3..5` secara lebih konsisten dibanding K-Means standar.
   - **HDBSCAN (`sklearn.cluster.HDBSCAN`)**: Pengembangan dari DBSCAN yang membentuk klaster berdasarkan kepadatan hierarkis (*variable-density clustering*) tanpa memerlukan satu nilai `eps` kaku. Model ini dipilih sebagai uji langsung apakah profil siswa di ruang 36 dimensi membentuk kelompok-kelompok topik padat yang sebelumnya gagal ditangkap oleh DBSCAN.
2. **Hyperparameter Tuning Terbatas**:
   - **K-Means**: variasi `k` (`2, 3, 4, 5`) dan `n_init` (`10, 20, 50`) untuk mengecek konvergensi optimasi pusat klaster.
   - **Gaussian Mixture Model (GMM)**: variasi `covariance_type` (`diag`, `tied`, `full`) pada `k=2..5` yang dievaluasi bersama **BIC** dan **AIC**.
   - **HDBSCAN**: variasi `min_cluster_size` (`30, 50, 100`) dan `min_samples` (`5, 10`).
   - **DBSCAN**: variasi `eps` (`1,2; 1,37; 1,6; 2,0; 2,5`) dan `min_samples` (`5, 10`) untuk memetakan batas sensitivitas kepadatan.
   - **Agglomerative Clustering**: variasi `linkage` (`ward`, `average`, `complete`) pada `k=2..4`.
3. **Evaluasi Penuh, Uji Kestabilan ARI, dan Pengukuran Bias Keaktifan**:
   - Semua model yang skalabel dievaluasi pada **seluruh 13.762 profil aktif**; Agglomerative dijalankan pada subsampel deterministik `2.500` profil karena kompleksitas memori $O(N^2)$.
   - Kestabilan diukur dengan **Adjusted Rand Index (ARI)** lintas 5 *random seed* dan 5 subsampel `80%`.
   - Untuk mengkuantifikasi bias keaktifan secara objektif, dihitung **Eta-squared ($\eta^2$)** dari `total_interests` terhadap label klaster (proporsi variansi total minat yang dijelaskan oleh pembagian klaster).

---

## 4. Experimental Setup

Seluruh eksperimen Milestone 2 diimplementasikan secara terpisah pada notebook `notebooks/milestone_2/m2_model_exploration.ipynb` agar artefak Milestone 1 tetap utuh dan dapat ditelusuri.

- **Data Input**: `outputs/preprocessing/X_active_log1p_scaled.csv` (**13.762 baris × 36 fitur minat** hasil `log1p` + `StandardScaler`), dipasangkan dengan `outputs/preprocessing/student_profiles_clean.csv` untuk pembacaan atribut `total_interests` dan `NumberOffriends` pada tahap evaluasi dan *profiling* pasca-klaster.
- **Lingkungan Perangkat Lunak**: Python dengan `scikit-learn==1.6.1`, `numpy==2.1.3`, `pandas==2.2.3`, `scipy==1.15.1`, `matplotlib==3.10.0`, `seaborn==0.13.2`, dan `joblib==1.4.2` (terdokumentasi pada `requirements-lock.txt`).
- **Pengendalian Reproducibility**:
  - Seed utama `RANDOM_STATE = 42`.
  - Daftar seed untuk uji kestabilan: `SEEDS = [42, 100, 202, 303, 404]`.
  - Subsampel Agglomerative diambil secara deterministik (`size=2500`, `replace=False`, `seed=42`).
  - Uji kestabilan subsampel mengambil `80%` dari `13.762` profil aktif (`11.009` profil) sebanyak 5 kali dengan seed deterministik (`s + 1000 + idx_run`) dan membandingkan label hasil fit subsampel terhadap penugasan model pada data penuh.
- **Metrik Evaluasi**:
  - *Internal Clustering Metrics*: **Silhouette Score** (lebih besar lebih baik), **Davies-Bouldin Index / DBI** (lebih kecil lebih baik), **Calinski-Harabasz Index / CH** (lebih besar lebih baik), serta **BIC/AIC** khusus untuk GMM.
  - *Keseimbangan & Cakupan*: **Ukuran klaster terkecil (%)** dan **persentase *noise* (%)**.
  - *Stabilitas*: **Mean ± Std ARI** antar seed (10 pasangan dari 5 seed) dan antar subsampel (5 ulangan).
  - *Diagnostik Bias Keaktifan*: **$\eta^2$ (`eta_sq_total_interests`)**.

---

## 5. Additional Model Implementation

Implementasi model tambahan dan tuning terbatas dilakukan dalam dua kelompok utama di `notebooks/milestone_2/m2_model_exploration.ipynb`:

1. **Bisecting K-Means (Kandidat Tambahan 1)**  
   Diimplementasikan menggunakan `sklearn.cluster.BisectingKMeans` pada `k = 2, 3, 4, 5` dengan `n_init = 20` dan dua strategi pemecahan klaster: `largest_cluster` (selalu memecah klaster dengan anggota terbanyak) dan `biggest_inertia` (memecah klaster dengan variansi internal/inertia terbesar). Setiap kandidat diukur inertia, metrik internal penuh, dan $\eta^2$ total minat.

2. **HDBSCAN (Kandidat Tambahan 2)**  
   Diimplementasikan menggunakan `sklearn.cluster.HDBSCAN` pada `min_cluster_size` $\in \{30, 50, 100\}$ dan `min_samples` $\in \{5, 10\}$. Label `-1` diperlakukan sebagai *noise*; metrik internal (Silhouette, DBI, CH) dan $\eta^2$ dihitung khusus pada titik *inlier* sembari melaporkan persentase *noise* secara transparan agar tidak menimbulkan perbandingan semu.

3. **Tuning Model Kandidat dari Milestone 1**  
   - **K-Means**: `k` $\in \{2, 3, 4, 5\}$ dan `n_init` $\in \{10, 20, 50\}$ (12 konfigurasi).
   - **Gaussian Mixture Model**: `covariance_type` $\in \{\text{diag}, \text{tied}, \text{full}\}$ dan `k` $\in \{2, 3, 4, 5\}$ dengan `n_init = 3` dan `reg_covar = 1e-5` (12 konfigurasi).
   - **DBSCAN**: `eps` $\in \{1,2; 1,37; 1,6; 2,0; 2,5\}$ dan `min_samples` $\in \{5, 10\}$ pada seluruh 13.762 profil aktif (10 konfigurasi).
   - **Agglomerative Clustering**: `linkage` $\in \{\text{ward}, \text{average}, \text{complete}\}$ dan `k` $\in \{2, 3, 4\}$ pada subsampel deterministik 2.500 profil (9 konfigurasi).

![Kurva BIC dan AIC Gaussian Mixture Model pada covariance type diag, tied, dan full untuk k=2 sampai 5](../outputs/milestone_2/figures/m2_gmm_bic_aic.png)

*Gambar 1. Kurva BIC dan AIC Gaussian Mixture Model untuk tipe kovarians `diag`, `tied`, dan `full` pada `k=2` sampai `5`. Tipe `diag` dan `full` mencapai BIC jauh lebih rendah daripada `tied` (`>1,28 juta`), menunjukkan bahwa fitur minat memiliki variansi per dimensi yang berbeda.*

![Grafik persentase noise dan Silhouette inlier HDBSCAN terhadap variasi min_cluster_size dan min_samples](../outputs/milestone_2/figures/m2_hdbscan_tuning.png)

*Gambar 2. Pengaruh `min_cluster_size` (`30, 50, 100`) dan `min_samples` (`5, 10`) pada HDBSCAN terhadap persentase noise dan Silhouette inlier. Kenaikan `min_samples` dari 5 ke 10 menaikkan Silhouette inlier, tetapi juga menaikkan proporsi noise dari ~57% menjadi ~64%–66%.*

---

## 6. Comparative Experimentation

### 6.1 Re-evaluasi Baseline Milestone 1 pada Data Penuh

**Tabel 1.** Re-evaluasi model Milestone 1 pada seluruh 13.762 profil aktif (`outputs/milestone_2/tables/m2_baseline_full_eval.csv`).

| Model | Cakupan | Klaster | Noise (%) | Min Clust (%) | Silhouette | Davies-Bouldin | Calinski-Harabasz | $\eta^2$ Total Minat |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Baseline M1: KMeans (`k=2, n_init=10`) | Full (13.762) | 2 | 0,0 | 16,27 | 0,2916 | 3,4015 | 847,87 | 0,3921 |
| M1 Candidate: GMM (`diag, k=2`) | Full (13.762) | 2 | 0,0 | 18,16 | 0,2305 | 3,9742 | 610,32 | 0,1551 |

Hasil pada 13.762 profil aktif konsisten dengan temuan subsampel 2.500 profil di Milestone 1 (`KMeans` Silhouette `0,2916` vs `0,3025`; `GMM` Silhouette `0,2305` vs `0,2402`), sekaligus menegaskan bahwa `KMeans (k=2)` menjelaskan **39,21% variansi total minat** ($\eta^2 = 0,3921$).

### 6.2 Ringkasan Hasil Hyperparameter Tuning (57 Konfigurasi)

Seluruh hasil 57 eksperimen tuning tersimpan di `outputs/milestone_2/tables/m2_tuning_results.csv`. Tabel 2 merangkum konfigurasi representatif dari setiap keluarga algoritma.

**Tabel 2.** Ringkasan hasil tuning perwakilan per keluarga model (`outputs/milestone_2/tables/m2_tuning_results.csv`).

| Keluarga Model | Konfigurasi | Cakupan | Klaster | Noise (%) | Min Clust (%) | Silhouette | Davies-Bouldin | Calinski-Harabasz | Inertia / BIC | $\eta^2$ Minat |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| KMeans | `k=2, n_init=10` | Full (13.762) | 2 | 0,0 | 16,27 | 0,2916 | 3,4015 | 847,87 | 466.676,33 | 0,3921 |
| KMeans | `k=2, n_init=20` | Full (13.762) | 2 | 0,0 | 15,94 | **0,2944** | 3,3849 | **847,88** | 466.675,85 | 0,3943 |
| KMeans | `k=2, n_init=50` | Full (13.762) | 2 | 0,0 | 15,96 | 0,2940 | 3,3845 | 847,88 | 466.675,82 | 0,3929 |
| KMeans | `k=3, n_init=20` | Full (13.762) | 3 | 0,0 | 5,59 | 0,1861 | 3,9253 | 663,66 | 451.842,96 | 0,4716 |
| KMeans | `k=4, n_init=20` | Full (13.762) | 4 | 0,0 | 3,01 | 0,1884 | 3,3852 | 605,07 | 437.684,62 | 0,4608 |
| KMeans | `k=5, n_init=20` | Full (13.762) | 5 | 0,0 | 3,00 | 0,1702 | 3,2812 | 565,69 | 425.453,53 | 0,4462 |
| BisectingKMeans | `k=2, largest_cluster` | Full (13.762) | 2 | 0,0 | 16,28 | 0,2915 | 3,4021 | 847,86 | 466.676,45 | 0,3919 |
| BisectingKMeans | `k=3, largest_cluster` | Full (13.762) | 3 | 0,0 | 2,42 | 0,1957 | 2,8861 | 610,04 | 455.078,10 | 0,3963 |
| BisectingKMeans | `k=4, largest_cluster` | Full (13.762) | 4 | 0,0 | 2,42 | 0,0988 | 3,4629 | 518,52 | 445.105,77 | 0,4226 |
| BisectingKMeans | `k=5, biggest_inertia` | Full (13.762) | 5 | 0,0 | 2,42 | 0,1031 | 3,5550 | 488,21 | 433.846,06 | 0,4474 |
| GaussianMixture | `k=2, cov=diag` | Full (13.762) | 2 | 0,0 | 19,26 | 0,2337 | 4,1176 | 598,22 | 707.229,77 | 0,1688 |
| GaussianMixture | `k=5, cov=diag` | Full (13.762) | 5 | 0,0 | 4,06 | 0,1184 | 4,4710 | 319,81 | **130.260,29** | 0,2748 |
| GaussianMixture | `k=2, cov=tied` | Full (13.762) | 2 | 0,0 | 4,48 | 0,2793 | 2,3012 | 505,24 | 1.341.908,70 | 0,0360 |
| GaussianMixture | `k=2, cov=full` | Full (13.762) | 2 | 0,0 | 18,29 | 0,2302 | 3,9915 | 608,06 | 693.339,65 | 0,1546 |
| HDBSCAN | `mcs=30, ms=5` | Full (13.762) | 46 | 57,32 | 0,51 | 0,1946* | 1,0811* | 222,17* | — | 0,3913 |
| HDBSCAN | `mcs=30, ms=10` | Full (13.762) | 44 | 64,29 | 0,61 | 0,2770* | 0,9347* | 243,01* | — | 0,4435 |
| HDBSCAN | `mcs=100, ms=5` | Full (13.762) | 31 | 57,50 | 1,98 | 0,1766* | 1,1478* | 307,10* | — | 0,3498 |
| DBSCAN | `eps=1,37, ms=10` | Full (13.762) | 66 | 80,06 | 0,36 | 0,5394* | 0,8889* | 247,97* | — | 0,2317 |
| DBSCAN | `eps=2,5, ms=5` | Full (13.762) | 45 | 51,16 | 0,07 | 0,1361* | 1,4636* | 83,09* | — | 0,0368 |
| Agglomerative | `k=2, linkage=ward` | Sub (2.500) | 2 | 0,0 | 5,88 | 0,3673 | 2,2824 | 156,02 | — | 0,2127 |
| Agglomerative | `k=2, linkage=average` | Sub (2.500) | 2 | 0,0 | 0,04 | 0,7410 | 0,1796 | 25,49 | — | 0,5129 |

*\*Nilai Silhouette, DBI, dan CH untuk HDBSCAN dan DBSCAN hanya dihitung pada profil inlier (bukan seluruh 13.762 profil).*

### 6.3 Uji Kestabilan Segmen (Adjusted Rand Index)

**Tabel 3.** Kestabilan penugasan klaster antar 5 *random seed* dan 5 subsampel 80% (`outputs/milestone_2/tables/m2_stability_ari.csv`).

| Keluarga Model | `k` | Seed ARI (Mean ± Std) | Subsample ARI (Mean ± Std) |
|---|---:|---:|---:|
| KMeans | 2 | **0,9907 ± 0,0062** | **0,9646 ± 0,0296** |
| KMeans | 3 | 0,9893 ± 0,0039 | 0,6228 ± 0,2783 |
| KMeans | 4 | **0,9444 ± 0,0402** | **0,9449 ± 0,0353** |
| KMeans | 5 | 0,7720 ± 0,1405 | 0,7779 ± 0,1749 |
| BisectingKMeans | 2 | 0,9832 ± 0,0106 | 0,9640 ± 0,0191 |
| BisectingKMeans | 3 | 0,6903 ± 0,2354 | 0,7764 ± 0,2290 |
| BisectingKMeans | 4 | 0,9800 ± 0,0084 | 0,9471 ± 0,0192 |
| BisectingKMeans | 5 | 0,7742 ± 0,1731 | 0,6722 ± 0,1347 |
| GMM (`diag`) | 2 | **1,0000 ± 0,0000** | **0,9960 ± 0,0011** |
| GMM (`diag`) | 3 | 0,6217 ± 0,2002 | 0,7135 ± 0,1629 |
| GMM (`diag`) | 4 | 0,5113 ± 0,1956 | 0,3676 ± 0,0698 |
| GMM (`diag`) | 5 | 0,4426 ± 0,1621 | 0,4318 ± 0,1751 |

![Grafik perbandingan kestabilan Adjusted Rand Index antar seed dan subsampel 80% untuk KMeans, BisectingKMeans, dan GMM](../outputs/milestone_2/figures/m2_stability_ari.png)

*Gambar 3. Kestabilan klaster berdasarkan Mean ARI antar 5 seed (kiri) dan 5 subsampel 80% (kanan) pada `k=2..5`. KMeans menunjukkan penurunan kestabilan tajam pada subsampel `k=3`, tetapi kembali sangat stabil pada `k=4` (`ARI ~0,94`), sedangkan GMM terus menurun setelah `k=2`.*

### 6.4 Perbandingan Final Model Milestone 2

**Tabel 4.** Tabel perbandingan utama model Milestone 2 pada 13.762 profil aktif (`outputs/milestone_2/tables/m2_model_comparison.csv`, dilengkapi baris pembanding `KMeans k=4`).

| Model | Konfigurasi | Klaster | Noise (%) | Min Clust (%) | Silhouette | DBI | CH | Seed ARI | Subsample ARI | $\eta^2$ Minat |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **KMeans** *(Terbaik Geometris)* | `k=2, n_init=20` | 2 | 0,0 | 15,94 | **0,2944** | 3,3849 | **847,88** | 0,9907 | 0,9646 | 0,3943 |
| **KMeans** *(Kandidat Topik Stabil)* | `k=4, n_init=20` | 4 | 0,0 | 3,01 | 0,1884 | 3,3852 | 605,07 | 0,9444 | 0,9449 | 0,4608 |
| KMeans | `k=3, n_init=20` | 3 | 0,0 | 5,59 | 0,1861 | 3,9253 | 663,66 | 0,9893 | 0,6228 | 0,4716 |
| BisectingKMeans | `k=2, largest_cluster` | 2 | 0,0 | 16,28 | 0,2915 | 3,4021 | 847,86 | 0,9832 | 0,9640 | 0,3919 |
| BisectingKMeans | `k=3, largest_cluster` | 3 | 0,0 | 2,42 | 0,1957 | 2,8861 | 610,04 | 0,6903 | 0,7764 | 0,3963 |
| GaussianMixture | `k=2, cov=diag` | 2 | 0,0 | 19,26 | 0,2337 | 4,1176 | 598,22 | **1,0000** | **0,9960** | **0,1688** |
| HDBSCAN | `mcs=30, ms=5` | 46 | 57,32 | 0,51 | 0,1946* | 1,0811* | 222,17* | — | — | 0,3913 |
| DBSCAN | `eps=2,5, ms=5` | 45 | 51,16 | 0,07 | 0,1361* | 1,4636* | 83,09* | — | — | 0,0368 |

![Grafik perbandingan Silhouette Score, Davies-Bouldin Index, dan Eta-squared Total Minat antar kandidat model M2](../outputs/milestone_2/figures/m2_model_comparison.png)

*Gambar 4. Perbandingan visual Silhouette Score, Davies-Bouldin Index, dan $\eta^2$ Total Minat pada model tanpa noise (13.762 profil aktif).*

### 6.5 Profil Segmen `K-Means` pada `k=2` sampai `k=5`

**Tabel 5.** Profil karakteristik klaster `KMeans (n_init=20)` untuk `k=2` hingga `k=5` (`outputs/milestone_2/tables/m2_k_sensitivity_profiles.csv`).

| `k` | Cluster ID | Jumlah Profil | % Aktif | Median Total Minat | Median Teman | 4 Fitur Z-Score Tertinggi |
|---:|---:|---:|---:|---:|---:|---|
| 2 | 1 | 11.568 | 84,06% | 5,0 | 20,0 | `marching (-0,02), tennis (-0,03), bible (-0,03), jesus (-0,04)` |
| 2 | 2 | 2.194 | 15,94% | 17,0 | 27,5 | `hair (1,25), kissed (0,93), sex (0,91), clothes (0,87)` |
| 3 | 1 | 9.529 | 69,24% | 4,0 | 18,0 | `marching (-0,01), tennis (-0,06), band (-0,07), sexy (-0,08)` |
| 3 | 2 | 769 | 5,59% | 21,0 | 20,0 | `kissed (2,50), sex (2,35), drugs (2,11), hair (2,00)` |
| 3 | 3 | 3.464 | 25,17% | 12,0 | 29,0 | `shopping (0,67), church (0,55), cute (0,41), hollister (0,40)` |
| 4 | 1 | 9.287 | 67,48% | 4,0 | 18,0 | `tennis (-0,07), sexy (-0,07), bible (-0,08), baseball (-0,08)` |
| 4 | 2 | 763 | 5,54% | 21,0 | 20,0 | `kissed (2,46), sex (2,35), drugs (2,15), hair (2,00)` |
| 4 | 3 | 3.298 | 23,96% | 12,0 | 29,0 | `shopping (0,71), church (0,54), cute (0,44), hollister (0,44)` |
| 4 | 4 | 414 | 3,01% | 10,0 | 24,0 | `marching (5,25), band (2,71), music (0,21), rock (0,13)` |
| 5 | 1 | 3.097 | 22,50% | 11,0 | 28,0 | `church (0,65), football (0,49), basketball (0,48), god (0,46)` |
| 5 | 2 | 8.731 | 63,44% | 4,0 | 18,0 | `sexy (-0,06), tennis (-0,07), death (-0,09), drunk (-0,09)` |
| 5 | 3 | 771 | 5,60% | 11,0 | 32,0 | `hollister (3,17), abercrombie (2,68), shopping (0,80), mall (0,52)` |
| 5 | 4 | 750 | 5,45% | 20,0 | 20,0 | `kissed (2,44), sex (2,38), drugs (2,10), hair (1,95)` |
| 5 | 5 | 413 | 3,00% | 10,0 | 24,0 | `marching (5,25), band (2,71), music (0,21), rock (0,13)` |

![Heatmap profil minat per klaster untuk KMeans log1p-scaled k=3](../outputs/milestone_2/figures/m2_best_model_heatmap.png)

*Gambar 5. Heatmap rata-rata z-score tiap fitur minat pada `KMeans (log1p-scaled, k=3)` yang memperlihatkan klaster mayoritas bernilai z-score negatif/rendah secara seragam, klaster topik spesifik (`kissed-sex-drugs-hair`), serta klaster campuran.*

---

## 7. Result Analysis and Discussion

1. **Kinerja Terbaik Secara Metrik vs Keterbatasan Segmentasi pada `KMeans k=2`**:  
   `KMeans (k=2, n_init=20)` meraih Silhouette tertinggi di antara model tanpa *noise* pada data penuh (`0,2944`), Calinski-Harabasz tertinggi (`847,88`), DBI kompetitif (`3,3849`), serta kestabilan sangat tinggi (`Seed ARI = 0,9907`, `Subsample ARI = 0,9646`). Menaikkan `n_init` dari `10` ke `20` memberi perbaikan kecil pada inertia dan Silhouette, sedangkan `n_init=50` sudah menunjukkan konvergensi penuh (`CH = 847,88`). Namun demikian, Tabel 5 memperlihatkan bahwa `k=2` membagi 84,06% profil (median total minat 5) versus 15,94% profil (median total minat 17) dengan $\eta^2 = 0,3943$. Hal ini membuktikan secara kuantitatif bahwa pembagian dua klaster masih didominasi volume aktivitas profil.

2. **Temuan Penting pada Kestabilan `KMeans k=4` Dibanding `k=3` dan `k=5`**:  
   Berbeda dari asumsi awal pada Milestone 1 yang hanya melihat skor Silhouette menurun setelah `k=2`, uji kestabilan ARI pada Milestone 2 mengungkap perilaku non-monotonik yang sangat informatif:
   - Pada `k=3`, kestabilan subsampel KMeans merosot tajam menjadi `0,6228 ± 0,2783` (rentan berubah komposisi saat sampel berkurang 20%).
   - Pada **`k=4`**, KMeans kembali **sangat stabil** (`Seed ARI = 0,9444 ± 0,0402`, `Subsample ARI = 0,9449 ± 0,0353`) dengan DBI yang menyamai `k=2` (`3,3852`) dan seluruh klaster tetap berada di atas ambang batas 2% (`3,01%`). Pada `k=4`, dua segmen topik spesifik terisolasi dengan tegas: segmen *romantis/penampilan/berisiko* (`5,54%`: `kissed +2,46, sex +2,35, drugs +2,15, hair +2,00`) dan segmen *marching band & musik* (`3,01%`: `marching +5,25, band +2,71`).
   - Pada `k=5`, meski muncul pemisahan segmen *belanja/merek* (`hollister +3,17, abercrombie +2,68`; `5,60%`), kestabilan kembali turun (`Seed ARI = 0,7720`, `Subsample ARI = 0,7779`).

3. **Evaluasi Model Tambahan 1 — `BisectingKMeans`**:  
   Pada `k=2`, `BisectingKMeans` identik dengan K-Means (`Sil = 0,2915`, `CH = 847,86`). Pada `k=3`, strateginya menghasilkan DBI terbaik di antara model partisional (`2,8861`), tetapi tidak stabil antar seed (`Seed ARI = 0,6903 ± 0,2354`) dan mengecilkan klaster minor menjadi `2,42%`. Pada `k=4` dan `k=5`, Silhouette justru anjlok ke `0,0988` dan `0,0167` (`largest_cluster`). Penyebabnya adalah sifat *greedy* pemecahan divisif: sekali batas klaster terbelah di tahap awal, `BisectingKMeans` tidak mengoptimalkan ulang batas antar-klaster secara global seperti Lloyd's K-Means.

4. **Evaluasi Model Tambahan 2 — `HDBSCAN` dan Tuning `DBSCAN`**:  
   `HDBSCAN` berhasil menurunkan persentase *noise* dibanding DBSCAN Milestone 1 (`57,32%` pada `mcs=30, ms=5` dibanding `80,06%–88,00%` pada DBSCAN `eps=1,37`). Meski demikian, lebih dari separuh profil (`57,32%–66,17%`) tetap diklasifikasikan sebagai *noise*, dan sisa *inlier*-nya terpecah menjadi `28–46` mikro-klaster berukuran kecil (`0,51%–2,19%`). Tuning `DBSCAN` hingga `eps=2,5` pun tetap menyisakan `51,16%` noise dengan klaster terkecil `0,07%`. Fakta ini memberikan bukti empiris penting: pada ruang 36 dimensi `log1p-scaled`, data siswa **tidak membentuk pulau-pulau kepadatan yang terpisah tegas**, melainkan satu awan kontinyu yang padat di pusat (profil dengan sedikit minat) dan menyebar tipis di wilayah topik spesifik.

5. **Evaluasi Tuning `GMM` dan `Agglomerative Clustering`**:  
   - **GMM**: Tipe kovarians `diag` dan `full` memberi nilai BIC jauh lebih baik daripada `tied` (`130.260` untuk `diag k=5` vs `>1,28 juta` untuk `tied`), yang wajar karena setiap topik minat punya ragam berbeda. Menariknya, `GMM (diag, k=2)` memiliki $\eta^2$ rendah (`0,1688`) dan kestabilan `k=2` nyaris sempurna (`1,0000`), tetapi Silhouette-nya lemah (`0,2337`) dan kestabilan ARI langsung runtuh di `k ≥ 3` (`0,6217 → 0,5113 → 0,4426`).
   - **Agglomerative**: Nilai Silhouette tinggi pada `average` dan `complete` (`0,7410`) ternyata merupakan artefak pemisahan outlier tunggal (`min_cluster_pct = 0,04%`, yaitu hanya 1 profil dari 2.500 yang dipisahkan ke klaster sendiri). Metode `ward` jauh lebih seimbang (`min_cluster_pct = 5,88%`, `Sil = 0,3673` pada subsampel), namun terkendala skalabilitas $O(N^2)$ memori dan ketiadaan metode `.predict()`.

6. **Kesimpulan Strategis Milestone 2**:  
   Meskipun `KMeans (k=2, n_init=20)` ditetapkan sebagai *benchmark* resmi dari Milestone 2 (`outputs/milestone_2/models/m2_best_model.joblib`), eksperimen lintas enam keluarga algoritma ini membuktikan bahwa **mengganti algoritma clustering saja tidak cukup**. Selama fitur masukan tetap berupa `log1p + StandardScaler` mentah pada 36 kata kunci, $\eta^2$ tetap tinggi (`0,39–0,47`) dan `63%–84%` profil selalu menumpuk di satu klaster berintensitas rendah.

---

## 8. Limitations and Observations

1. **Dominasi Volume Aktivitas pada Ruang Fitur Saat Ini**: Nilai $\eta^2$ antara `0,39` hingga `0,47` pada K-Means mengonfirmasi bahwa jarak Euclidean pada `log1p-scaled` masih mencampuradukkan *seberapa sering siswa menulis* dengan *apa minat siswa tersebut*.
2. **Penumpukan Klaster Umum**: Bahkan pada `k=4` yang paling stabil di atas `k=2`, sebesar `67,48%` profil aktif tetap terkumpul dalam satu klaster umum tanpa ciri topik menonjol.
3. **Sparsity Tinggi (87,80% Nol) & Fitur Ekstrem**: Beberapa kata kunci sangat jarang muncul (`bible` 1,5%) atau bervariansi ekstrem (`blonde` maks 327), sehingga memengaruhi jarak Euclidean dan menyulitkan algoritma berbasis kepadatan (`HDBSCAN`, `DBSCAN`).
4. **Ketiadaan Label Eksternal & Skalabilitas Hierarkis**: Evaluasi masih mengandalkan metrik internal dan kestabilan ARI; selain itu, `AgglomerativeClustering` baru dapat dijalankan pada subsampel 2.500 profil.
5. **Sensitivitas Data Mentah Belum Diuji**: Pengaruh baris duplikat (318 baris terlibat) serta ~19,5% imputasi usia belum diisolasi pada tahap ini dan dicadangkan untuk evaluasi diagnostik lanjutan.

---

## 9. Next-Stage Plan (Pertemuan 10–14)

Rencana pengembangan selanjutnya disusun langsung berdasarkan temuan dan keterbatasan Milestone 2:

| Tahap | Fokus Pekerjaan | Keterkaitan dengan Temuan Milestone 2 |
|---|---|---|
| **Pertemuan 10 (Milestone 3)** | **Feature Analysis, Feature Engineering, & Feature Selection** | Mengatasi akar masalah $\eta^2 = 0,39–0,47$ melalui analisis sparsity/korelasi 36 fitur, pengujian *Row-wise L2 Normalization* (menghilangkan efek volume total minat) dan/atau agregasi 6 domain semantik, seleksi fitur *unsupervised* (prevalensi/variansi/redundansi + *surrogate feature importance*), serta perbandingan konsisten **Exp A (Original) vs Exp B (Engineered) vs Exp C (Selected) vs Exp D (Engineered + Selected)** memakai model terbaik M2 (`KMeans`). |
| **Pertemuan 11 (Milestone 4)** | **Advanced Models & Representations** | Mengeksplorasi representasi teks/frekuensi lanjutan (misalnya pembobotan **TF-IDF**, reduksi dimensi **TruncatedSVD/UMAP**, atau *Spherical/Spectral Clustering*) di atas konfigurasi fitur terbaik Milestone 3, lalu membandingkannya dengan hasil terbaik P09–P10. |
| **Pertemuan 12–13 (Milestone 5)** | **Deep Diagnostic, Error Analysis, & Sensitivity Checks** | Menganalisis profil *borderline* yang berpindah klaster, menguji sensitivitas hasil terhadap baris duplikat dan ~19,5% imputasi `age`, serta melakukan validasi kualitatif segmen terhadap atribut profil (`gender`, `gradyear`, `NumberOffriends`). |
| **Pertemuan 14 (UAS)** | **Final Model Selection & Presentation Defense** | Menetapkan model dan jumlah klaster final berdasarkan gabungan metrik, kestabilan ARI, dan keterbacaan segmen, lalu menyusun laporan final (10–15 halaman) serta presentasi tanya jawab. |

---

## 10. References

- Arthur, D., & Vassilvitskii, S. (2007). k-means++: The advantages of careful seeding. *Proceedings of the 18th Annual ACM-SIAM Symposium on Discrete Algorithms*, 1027–1035.
- Caliński, T., & Harabasz, J. (1974). A dendrite method for cluster analysis. *Communications in Statistics*, 3(1), 1–27.
- Campello, R. J. G. B., Moulavi, D., & Sander, J. (2013). Density-based clustering based on hierarchical density estimates. *Advances in Knowledge Discovery and Data Mining (PAKDD 2013)*, 160–172.
- Davies, D. L., & Bouldin, D. W. (1979). A cluster separation measure. *IEEE Transactions on Pattern Analysis and Machine Intelligence*, PAMI-1(2), 224–227.
- Dempster, A. P., Laird, N. M., & Rubin, D. B. (1977). Maximum likelihood from incomplete data via the EM algorithm. *Journal of the Royal Statistical Society: Series B*, 39(1), 1–22.
- Ester, M., Kriegel, H.-P., Sander, J., & Xu, X. (1996). A density-based algorithm for discovering clusters in large spatial databases with noise. *Proceedings of the Second International Conference on Knowledge Discovery and Data Mining (KDD-96)*, 226–231.
- Hubert, L., & Arabie, P. (1985). Comparing partitions. *Journal of Classification*, 2(1), 193–218.
- Lloyd, S. P. (1982). Least squares quantization in PCM. *IEEE Transactions on Information Theory*, 28(2), 129–136.
- Pedregosa, F., Varoquaux, G., Gramfort, A., Michel, V., Thirion, B., Grisel, O., et al. (2011). Scikit-learn: Machine learning in Python. *Journal of Machine Learning Research*, 12, 2825–2830.
- Rousseeuw, P. J. (1987). Silhouettes: A graphical aid to the interpretation and validation of cluster analysis. *Journal of Computational and Applied Mathematics*, 20, 53–65.
- Steinbach, M., Karypis, G., & Kumar, V. (2000). A comparison of document clustering techniques. *KDD Workshop on Text Mining*, 400(1), 525–526.
- Ward, J. H. (1963). Hierarchical grouping to optimize an objective function. *Journal of the American Statistical Association*, 58(301), 236–244.
- zabihullah18. (t.t.). *Students Social Network Profile Clustering* [Dataset]. Kaggle. https://www.kaggle.com/datasets/zabihullah18/students-social-network-profile-clustering

---

## Lampiran: Daftar Berkas Hasil Eksperimen Milestone 2

| Jenis | Berkas | Isi |
|---|---|---|
| Notebook | `notebooks/milestone_2/m2_model_exploration.ipynb` | Eksekusi penuh tuning, perbandingan model, uji ARI, dan profiling |
| Tabel | `outputs/milestone_2/tables/m2_baseline_full_eval.csv` | Re-evaluasi KMeans & GMM M1 pada 13.762 profil aktif |
| Tabel | `outputs/milestone_2/tables/m2_tuning_results.csv` | Hasil 57 konfigurasi tuning lintas 6 algoritma |
| Tabel | `outputs/milestone_2/tables/m2_stability_ari.csv` | Uji kestabilan ARI antar seed dan antar subsampel 80% (`k=2..5`) |
| Tabel | `outputs/milestone_2/tables/m2_model_comparison.csv` | Ringkasan perbandingan akhir model Milestone 2 |
| Tabel | `outputs/milestone_2/tables/m2_k_sensitivity_profiles.csv` | Profil segmen `KMeans (n_init=20)` untuk `k=2..5` |
| Gambar | `outputs/milestone_2/figures/m2_gmm_bic_aic.png` | Kurva BIC & AIC GMM (`diag`, `tied`, `full`) |
| Gambar | `outputs/milestone_2/figures/m2_hdbscan_tuning.png` | Kurva persentase noise & Silhouette inlier HDBSCAN |
| Gambar | `outputs/milestone_2/figures/m2_stability_ari.png` | Grafik kestabilan ARI `k=2..5` |
| Gambar | `outputs/milestone_2/figures/m2_model_comparison.png` | Perbandingan visual Silhouette, DBI, dan $\eta^2$ Total Minat |
| Gambar | `outputs/milestone_2/figures/m2_best_model_heatmap.png` | Heatmap z-score profil minat `KMeans k=3` |
| Model | `outputs/milestone_2/models/m2_best_model.joblib` | Model benchmark Milestone 2 (`KMeans k=2, n_init=20`) |
| Dependency | `requirements-lock.txt` | Versi paket terkunci untuk reproduksibilitas eksperimen |
