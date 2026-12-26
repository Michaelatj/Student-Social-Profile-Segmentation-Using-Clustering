# LAPORAN MILESTONE 3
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

## 1. Project Overview and Previous Findings

Proyek ini membangun segmentasi profil siswa pada jaringan sosial menggunakan pendekatan *unsupervised learning* (clustering) karena dataset tidak menyediakan label kebenaran (*ground-truth labels*). Dataset bersumber dari Kaggle (*Students Social Network Profile Clustering*, `data/Clustering_Marketing.csv`) dan memuat **15.000 profil siswa** dengan **40 kolom**:
- **36 fitur minat** berupa bilangan bulat non-negatif yang mencatat frekuensi kemunculan kata kunci dalam enam kelompok tema (*olahraga*, *penampilan/romantis*, *musik*, *belanja/merek*, *religi*, dan *morbid/berisiko*).
- **4 atribut profil** (`gradyear`, `gender`, `age`, `NumberOffriends`) yang dikeluarkan sepenuhnya dari proses pembentukan klaster guna mencegah kebocoran demografis (*demographic leakage*) dan ketimpangan skala; keempat atribut ini baru dibaca setelah label klaster terbentuk untuk menafsirkan segmen.

Pada tahap *preprocessing* Milestone 1, sebanyak **1.238 profil *all-zero*** (8,25% dari 15.000 profil, dengan seluruh 36 fitur minat bernilai nol) dipisahkan lebih awal sebagai **Segmen 0** (*"No recorded interests"*). Pemodelan selanjutnya dijalankan pada **13.762 profil aktif**. Meskipun Milestone 2 telah menguji enam keluarga algoritma pada seluruh profil aktif, eksperimen tersebut menunjukkan bahwa mengganti algoritma clustering tidak menyelesaikan bias volume aktivitas ($\eta^2 = 0,3943\text{–}0,4608$) maupun penumpukan `63%–84%` profil di satu klaster mayoritas. Oleh sebab itu, **Milestone 3 (Pertemuan 10)** memfokuskan pekerjaan pada kualitas dan representasi fitur melalui:
1. Diagnostik kuantitatif terhadap 36 fitur minat (*sparsity*, variansi, *skewness*, konektivitas korelasi, *PCA loadings*, dan bias aktivitas per fitur).
2. Rekayasa fitur bebas *leakage* untuk memutus dominasi volume kata kunci (*Row-wise L2 Normalization* dan agregasi 6 domain semantik).
3. Seleksi fitur *unsupervised* (*Variance Threshold* vs seleksi multi-kriteria *Prevalence & Connectivity*).
4. Perbandingan konsisten enam konfigurasi fitur (`Exp A`, `Exp B1`, `Exp B2`, `Exp C1`, `Exp C2`, dan `Exp D`) pada `k = 2..6`, disertai interpretasi *post-hoc* dan penyiapan artefak fitur untuk Milestone 4.

---

## 2. Review of Previous Model Experiments

Pada Milestone 2 ([Milestone_2_Report.md](Milestone_2_Report.md)), enam keluarga algoritma dievaluasi pada **13.762 profil aktif** dengan representasi dasar `log1p + StandardScaler` (36 fitur):
- **`KMeans (k=2, n_init=20)`** tercatat sebagai benchmark terbaik Milestone 2 dari sisi geometri dasar dan stabilitas (`Silhouette = 0,2944`, `Davies-Bouldin = 3,3849`, `Calinski-Harabasz = 847,88`, `Seed ARI = 0,9907`, `Subsample ARI = 0,9646`). Kendati demikian, `84,06%` profil menumpuk pada satu klaster berintensitas rendah sementara klaster kedua menampung `15,94%` profil dengan total minat tinggi ($\eta^2 = 0,3943$).
- **`KMeans (k=4, n_init=20)`** menjadi kandidat segmentasi topik yang paling stabil (`Seed ARI = 0,9444`, `Subsample ARI = 0,9449`, `Min Clust = 3,01%`) karena mampu mengisolasi kelompok *romantis/risiko* (`5,54%`) dan *marching band* (`3,01%`), tetapi masih menyisakan `67,48%` profil pada klaster umum dengan bias aktivitas lebih tinggi ($\eta^2 = 0,4608$).
- **`BisectingKMeans`** memburuk pada `k = 4..5` (`Silhouette = 0,0988` dan `0,1031`), sedangkan **`GaussianMixture (diag)`** runtuh stabilitasnya pada `k >= 3` (`Subsample ARI` turun ke `0,3676–0,7135`).
- **Model berbasis kepadatan (`HDBSCAN` dan `DBSCAN`)** gagal mempartisi populasi karena `57,32%–66,17%` profil pada `HDBSCAN` dan `51,16%–80,06%` pada `DBSCAN` ditandai sebagai *noise*. Temuan ini memastikan bahwa awan data pada ruang `log1p + StandardScaler` tidak membentuk gugus kepadatan terpisah, melainkan berpusat padat di sekitar profil beraktivitas rendah.

Berdasarkan temuan tersebut, **`KMeans (n_init=20)`** ditetapkan sebagai model evaluasi yang dikunci pada seluruh eksperimen Milestone 3 agar perbedaan kinerja sepenuhnya mencerminkan perubahan representasi dan seleksi fitur, bukan variasi algoritma.

---

## 3. Dataset and Feature Characteristics

Seluruh eksperimen Milestone 3 memakai **36 fitur minat** pada **13.762 profil aktif** (`outputs/preprocessing/X_interest_raw.csv` diselaraskan dengan indeks `profiles_active.csv`). Karakteristik struktural fitur sebelum transformasi dirangkum sebagai berikut:
- **Tipe dan kelengkapan data:** Seluruh 36 fitur bertipe `int64` non-negatif dengan **0 *missing values***.
- **Struktur domain semantik:** Berdasarkan kamus topik sejak Milestone 1, ke-36 kata kunci terbagi menjadi enam domain tanpa tumpang tindih: `dom_sports` (10 fitur), `dom_appearance` (8 fitur), `dom_music` (5 fitur), `dom_shopping` (5 fitur), `dom_religion` (4 fitur), dan `dom_risk` (4 fitur).
- **Sparsity tinggi:** Pada subhimpunan aktif, **86,71%** sel bernilai nol (87,80% jika menyertakan 1.238 profil *all-zero*). Prevalensi kemunculan fitur berkisar dari `music` (`48,40%`), `god` (`28,92%`), dan `shopping` (`28,02%`) hingga `bible` (`1,67%`) dan `marching` (`3,14%`).
- **Kemiringan distribusi ekstrem (*right-skewness*):** Seluruh fitur condong ke kanan dengan beberapa nilai ekstrem nyata, seperti `blonde` (`raw_max = 327`, `raw_skew = 112,32`) dan `sex` (`raw_max = 114`, `raw_skew = 48,01`). Transformasi `log1p` menekan kemiringan tersebut tanpa membuang observasi.

---

## 4. Feature Analysis

Diagnostik menyeluruh pada seluruh 36 fitur di ruang `log1p` dan `log1p + StandardScaler` disimpan pada `outputs/milestone_3/tables/m3_feature_diagnostics.csv`. Analisis mengidentifikasi dua fenomena struktural yang menjelaskan kelemahan model Milestone 2.

### 4.1 Pendorong Bias Aktivitas dan *Variance Trap*

Korelasi setiap fitur terhadap `log1p(total_interests)` menunjukkan bahwa fitur berprevalensi tinggi naik secara bersamaan saat siswa menulis banyak kata kunci. Pada saat yang sama, perbandingan antara `log1p_var` dan korelasi antarfitur maksimum (`max_abs_corr`) mengungkap adanya ***Variance Trap***: fitur dengan variansi rendah tidak seragam sifatnya, karena sebagian merupakan penanda komunitas *niche* yang sangat kohesif sementara yang lain berdiri terisolasi.

**Tabel 1.** Ringkasan fitur paling bias aktivitas, fitur bervariansi terendah (*Variance Trap*), dan fitur terisolasi (`outputs/milestone_3/tables/m3_feature_diagnostics.csv`).

| Kategori Diagnostik | Fitur | Domain | Prevalensi (%) | Variansi `log1p` | Max Abs Corr (Partner) | PCA Loading Score | Korelasi dgn `log1p(total_interests)` |
|---|---|---|---:|---:|---:|---:|---:|
| Bias aktivitas tertinggi | `hair` | `dom_appearance` | 24,76 | 0,2138 | 0,3323 (`kissed`) | 0,01322 | **0,4748** |
| Bias aktivitas tertinggi | `music` | `dom_music` | 48,40 | 0,2585 | 0,2031 (`rock`) | 0,01557 | **0,3979** |
| Bias aktivitas tertinggi | `god` | `dom_religion` | 28,92 | 0,2176 | 0,2493 (`jesus`) | 0,01214 | **0,3540** |
| Bias aktivitas tertinggi | `dance` | `dom_music` | 24,15 | 0,2147 | 0,1632 (`hair`) | 0,01218 | **0,3455** |
| Bias aktivitas tertinggi | `sex` | `dom_appearance` | 11,55 | 0,1177 | 0,4231 (`kissed`) | 0,01411 | **0,3416** |
| Variansi rendah — terhubung kuat | `marching` | `dom_music` | 3,14 | **0,0246** | **0,4960** (`band`) | **0,02121** | 0,1354 |
| Variansi rendah — terhubung kuat | `abercrombie` | `dom_shopping` | 4,48 | **0,0284** | **0,4892** (`hollister`) | **0,02037** | 0,1955 |
| Variansi rendah — terhubung kuat | `hollister` | `dom_shopping` | 5,81 | **0,0400** | **0,4892** (`abercrombie`) | **0,02018** | 0,2043 |
| Variansi rendah — terhubung sedang | `drugs` | `dom_risk` | 4,75 | **0,0346** | 0,2761 (`hair`) | 0,01183 | 0,2428 |
| Ultra-jarang & terisolasi | `bible` | `dom_religion` | **1,67** | **0,0119** | 0,1997 (`jesus`) | 0,01017 | 0,1225 |
| Variansi sedang — terisolasi | `tennis` | `dom_sports` | 5,42 | 0,0519 | **0,0566** (`sports`) | 0,02070 | 0,1463 |
| Variansi sedang — terisolasi | `cheerleading` | `dom_sports` | 6,69 | 0,0619 | **0,1081** (`shopping`) | 0,02043 | 0,1822 |
| Variansi sedang — terisolasi | `hot` | `dom_appearance` | 10,05 | 0,0681 | **0,1138** (`cute`) | 0,01202 | 0,2041 |
| Variansi tinggi — terisolasi | `soccer` | `dom_sports` | 11,12 | 0,1279 | **0,1143** (`sports`) | 0,01101 | 0,2264 |

![Diagnostik Variance Trap dan pendorong bias volume aktivitas pada 36 fitur minat](../outputs/milestone_3/figures/m3_feature_diagnostics.png)

*Gambar 1. Kiri: Pemetaan variansi `log1p` terhadap korelasi maksimum absolut (`max_abs_corr`) yang memperlihatkan fitur komunitas niche (`marching`, `abercrombie`, `hollister`, `drugs`) berada di bawah batas variansi `0,05` tetapi memiliki keterhubungan kuat di atas `0,15`. Kanan: 15 fitur dengan korelasi tertinggi terhadap `log1p(total_interests)` yang memicu bias volume pada Milestone 2.*

### 4.2 Struktur Korelasi dan Kontribusi Laten PCA

Pada ruang `log1p + StandardScaler`, sebanyak **13 komponen utama (`n_pc50 = 13`)** diperlukan untuk menjelaskan **50,83%** variansi total, menandakan informasi minat tersebar ke banyak dimensi dan tidak dapat dipadatkan ke dua komponen saja. Dua pasangan korelasi tertinggi justru berasal dari fitur bervariansi rendah: `band–marching` (`r = 0,4960`) dan `hollister–abercrombie` (`r = 0,4892`), disusul `sex–kissed` (`r = 0,4231`) dan `kissed–hair` (`r = 0,3323`). Sebaliknya, `tennis` memiliki korelasi tertinggi hanya `0,0566`, yang menandakan kemunculannya hampir independen dari kata kunci lain.

![Top 15 pasangan korelasi positif log1p dan kontribusi PCA loading 36 fitur](../outputs/milestone_3/figures/m3_correlation_and_pca_loadings.png)

*Gambar 2. Kiri: 15 pasangan fitur dengan korelasi Pearson tertinggi pada data `log1p`. Kanan: Skor kontribusi *variance-weighted squared loading* pada 13 komponen utama pertama PCA.*

---

## 5. Feature Engineering Strategy

Dua transformasi fitur *stateless* (dihitung murni per baris tanpa parameter populasi) dirancang untuk menghilangkan efek panjang vektor profil dan menekan *sparsity* tanpa mengandalkan label klaster maupun atribut demografis:

1. **`Exp B1` — *Row-wise L2 Normalization* pada `log1p` (36 fitur):**
   Setiap vektor profil $x_i \in \mathbb{R}^{36}$ hasil `log1p` dinormalisasi ke *unit hypersphere* ($\hat{x}_i = x_i / \|x_i\|_2$). Pada ruang `Exp A` (`log1p + StandardScaler`), panjang norma L2 bervariasi lebar (`mean = 5,4348`, `std = 2,5422`) dan berkorelasi kuat dengan jumlah total minat (`r = 0,8424`), sehingga jarak Euclidean langsung memisahkan siswa yang menulis banyak kata kunci dari siswa yang menulis sedikit. Setelah normalisasi L2 pada `Exp B1`, norma setiap profil konstan bernilai `1,0000` (`std = 0,0000`), sehingga algoritma K-Means bekerja setara *Spherical K-Means* yang hanya membandingkan **komposisi/arah minat**, bukan volume ketikan.
2. **`Exp B2` — *Semantic Domain Interest Profile* + *Row-wise L2 Normalization* (6 fitur):**
   Ke-36 fitur `log1p` diagregasi menjadi enam fitur domain (`dom_sports`, `dom_appearance`, `dom_music`, `dom_shopping`, `dom_religion`, `dom_risk`) menggunakan **rata-rata `log1p` per domain** sebelum dinormalisasi L2 per baris. Pemilihan rata-rata—bukan penjumlahan—mencegah domain beranggotakan 10 kata kunci (`dom_sports`) mendominasi domain beranggotakan 4 kata kunci (`dom_religion` dan `dom_risk`). Langkah ini memangkas dimensi sebesar **83,3%** (`36 → 6`) dan menurunkan *sparsity* secara drastis dari **86,71%** menjadi **50,60%**.

**Tabel 2.** Perbandingan karakteristik representasi fitur sebelum dan sesudah *Feature Engineering*.

| Representasi | Dimensi | Sparsity (%) | Norma L2 Baris (Mean ± Std) | Keterkaitan Norma dgn `total_interests` |
|---|---:|---:|---:|---|
| Raw Active (36D) | 36 | 86,71 | 3,7589 ± 4,0405 | Kuat (`r = 0,8829`) |
| `Exp A`: `log1p + StandardScaler` (36D) | 36 | 0,00* | 5,4348 ± 2,5422 | Kuat (`r = 0,8424`) |
| `Exp B1`: `log1p + Row-L2` (36D) | 36 | 86,71 | **1,0000 ± 0,0000** | Tereliminasi (norma konstan `1,0`) |
| `Exp B2`: `6 Domain Semantik + Row-L2` (6D) | **6** | **50,60** | **1,0000 ± 0,0000** | Tereliminasi (norma konstan `1,0`) |

*\*Pada `Exp A`, nilai nol berubah menjadi bilangan negatif akibat pemusatan mean oleh `StandardScaler`, sedangkan struktur informasi nol tetap tidak berubah.*

![Perbandingan norma L2 profil dan penurunan sparsity sebelum vs sesudah Feature Engineering](../outputs/milestone_3/figures/m3_before_after_engineering.png)

*Gambar 3. Kiri: Perbandingan norma L2 vektor profil terhadap `total_interests` antara `Exp A` (norma membesar seiring total minat) dan `Exp B1` (norma konstan `1,0`). Kanan: Penurunan persentase sel bernilai nol dari `86,71%` (36 fitur) menjadi `50,60%` (6 domain semantik).*

---

## 6. Feature Selection Method

Karena proyek ini bersifat *unsupervised*, seleksi fitur tidak boleh memakai label klaster sebelum pemodelan (*circularity*) maupun atribut profil (*demographic leakage*). Dua metode seleksi *label-free* diuji dan dibandingkan terhadap representasi penuh:

1. **`Exp C1` — *Variance Threshold Baseline* (`log1p_var >= 0,05`, 31 fitur):**
   Menguji pendekatan baku pemangkasan fitur berdasarkan variansi terendah. Ambang `0,05` membuang **5 fitur** (`marching`, `bible`, `hollister`, `abercrombie`, `drugs`) dan menghasilkan **31 profil** (0,23%) yang seluruh fitur tersisanya bernilai nol. Metode ini sengaja dipasang sebagai pembanding untuk menguji apakah penyaringan berbasis variansi polos merusak struktur komunitas *niche*.
2. **`Exp C2` — *Multi-Criteria Unsupervised Selection: Prevalence & Connectivity* (`prev_pct >= 2,0%` dan `max_abs_corr >= 0,15`, 28 fitur):**
   Mempertahankan fitur yang muncul minimal pada `2,0%` profil aktif serta memiliki keterhubungan ko-kemunculan bermakna dengan minimal satu fitur lain (`max_abs_corr >= 0,15`). Aturan ini membuang **8 fitur** yang ultra-jarang atau terisolasi (`soccer`, `softball`, `swimming`, `cheerleading`, `tennis`, `sexy`, `hot`, `bible`), sembari menyelamatkan seluruh penanda komunitas *niche* (`marching`, `hollister`, `abercrombie`, `drugs`). Sebagai konsekuensi, sebanyak **275 profil** (2,00%) yang hanya memiliki minat pada fitur terbuang menjadi vektor nol.
3. **`Exp D` — *Engineered + Selected* (28 fitur):**
   Menggabungkan 28 fitur terpilih dari `Exp C2` dengan *Row-wise L2 Normalization* (`Normalizer(norm="l2")`). Fungsi normalisasi mempertahankan `275` profil vektor nol sebagai vektor nol yang aman tanpa menghasilkan nilai `NaN`.

**Tabel 3.** Daftar 12 fitur yang dibuang pada `Exp C1` atau `Exp C2` beserta alasannya (`outputs/milestone_3/tables/m3_feature_selection_summary.csv`).

| Fitur | Domain | Prev (%) | Var `log1p` | Max Abs Corr | Keputusan `Exp C1` (`Var >= 0,05`) | Keputusan `Exp C2` (`Prev >= 2% & Corr >= 0,15`) |
|---|---|---:|---:|---:|---|---|
| `bible` | `dom_religion` | 1,67 | 0,0119 | 0,1997 | Dibuang (`log1p_var < 0,05`) | Dibuang (`ultra-rare: prev < 2,0%`) |
| `marching` | `dom_music` | 3,14 | 0,0246 | 0,4960 | Dibuang (`log1p_var < 0,05`) | **Dipertahankan** |
| `abercrombie` | `dom_shopping` | 4,48 | 0,0284 | 0,4892 | Dibuang (`log1p_var < 0,05`) | **Dipertahankan** |
| `drugs` | `dom_risk` | 4,75 | 0,0346 | 0,2761 | Dibuang (`log1p_var < 0,05`) | **Dipertahankan** |
| `hollister` | `dom_shopping` | 5,81 | 0,0400 | 0,4892 | Dibuang (`log1p_var < 0,05`) | **Dipertahankan** |
| `tennis` | `dom_sports` | 5,42 | 0,0519 | 0,0566 | Dipertahankan | Dibuang (`low connectivity < 0,15`) |
| `cheerleading` | `dom_sports` | 6,69 | 0,0619 | 0,1081 | Dipertahankan | Dibuang (`low connectivity < 0,15`) |
| `hot` | `dom_appearance` | 10,05 | 0,0681 | 0,1138 | Dipertahankan | Dibuang (`low connectivity < 0,15`) |
| `swimming` | `dom_sports` | 10,84 | 0,0709 | 0,1336 | Dipertahankan | Dibuang (`low connectivity < 0,15`) |
| `softball` | `dom_sports` | 8,68 | 0,0934 | 0,1336 | Dipertahankan | Dibuang (`low connectivity < 0,15`) |
| `soccer` | `dom_sports` | 11,12 | 0,1279 | 0,1143 | Dipertahankan | Dibuang (`low connectivity < 0,15`) |
| `sexy` | `dom_appearance` | 11,02 | 0,0732 | 0,1486 | Dipertahankan | Dibuang (`low connectivity < 0,15`) |

Metode interpretasi *supervised* tidak digunakan pada tahap seleksi fitur; teknik ANOVA $\eta^2$ dan *Surrogate Random Forest Permutation Importance* baru dijalankan *post-hoc* setelah klaster pemenang terbentuk untuk menjelaskan kontribusi fitur.

---

## 7. Experimental Design

Seluruh eksperimen komparatif dieksekusi melalui `notebooks/milestone_3/m3_feature_engineering_selection.ipynb` pada **13.762 profil aktif** dengan protokol tetap sebagai berikut:
- **Algoritma yang dikunci:** `KMeans(n_init=20, random_state=42)` dijalankan pada rentang `k = 2, 3, 4, 5, 6` untuk keenam konfigurasi fitur (`Exp A`, `Exp B1`, `Exp B2`, `Exp C1`, `Exp C2`, `Exp D`), menghasilkan **30 konfigurasi uji**.
- **Metrik evaluasi konsisten:**
  1. *Metrik internal:* **Silhouette Score** (lebih besar lebih baik), **Davies-Bouldin Index / DBI** (lebih kecil lebih baik), dan **Calinski-Harabasz Index / CH** (lebih besar lebih baik).
  2. *Keseimbangan klaster:* **Min Cluster (%)** dengan ambang kelayakan $\ge 2,0\%$ dan **Max Cluster (%)** untuk mendeteksi penumpukan mayoritas.
  3. *Kestabilan partisi:* **Seed ARI (Mean ± Std)** antar 5 seed (`[42, 100, 202, 303, 404]`, 10 pasangan) dan **Subsample ARI (Mean ± Std)** antar 5 subsampel 80% (`11.009` profil) terhadap partisi penuh `seed=42`.
  4. *Diagnostik bias volume:* **$\eta^2$ `total_interests`** (*eta_sq_total_interests*) untuk mengukur proporsi variansi total minat yang dijelaskan oleh pembagian klaster.
- **Aturan keputusan multi-kriteria:** Karena nilai Silhouette bergantung pada dimensi dan geometri ruang fitur, pemilihan konfigurasi pemenang untuk segmentasi topik (`k >= 3` dan `min_cluster_pct >= 2,0%`) menggunakan skor komposit terboboti: **35% stabilitas ARI** ($\text{rata-rata Seed & Subsample ARI}$), **30% anti-bias aktivitas** ($1 - \eta^2$), **20% keseimbangan klaster** ($1 - \text{MaxClust\%}/100$), dan **15% Silhouette ternormalisasi**.
- **Pengendalian *data leakage*:** Keempat atribut profil dikecualikan dari seluruh matriks input; transformasi `Row-L2` dan agregasi domain bersifat *stateless*; seleksi fitur pada `Exp C1`/`C2` sepenuhnya *label-free*; serta interpretasi *Surrogate Random Forest* dilakukan *post-hoc* pada *holdout split* 20%.

---

## 8. Comparative Feature Experimentation

Hasil lengkap 30 eksperimen tersimpan pada `outputs/milestone_3/tables/m3_experiment_comparison.csv`. Tabel 4 merangkum konfigurasi kunci dari masing-masing kelompok eksperimen.

**Tabel 4.** Perbandingan performa `KMeans (n_init=20)` lintas 6 konfigurasi fitur pada `13.762` profil aktif (`outputs/milestone_3/tables/m3_experiment_comparison.csv`).

| Eksperimen | Dimensi | `k` | Min / Max Clust (%) | Silhouette | DBI | CH | Seed ARI | Subsample ARI | $\eta^2$ Minat | Waktu (dtk) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `Exp A` (M2 Benchmark) | 36 | 2 | 15,94 / 84,06 | 0,2944 | 3,3849 | 847,88 | 0,9907 | 0,9646 | 0,3943 | 0,18 |
| `Exp A` (M2 Topik Stabil) | 36 | 4 | 3,01 / 67,48 | 0,1884 | 3,3852 | 605,07 | 0,9444 | 0,9449 | 0,4608 | 0,18 |
| `Exp A` (Original) | 36 | 6 | 2,97 / 56,09 | 0,1335 | 3,1834 | 526,95 | 0,7953 | 0,6877 | 0,4415 | 0,19 |
| `Exp B1` (Row-L2) | 36 | 2 | 37,92 / 62,08 | 0,0631 | 3,3963 | 1.064,27 | 0,9975 | 0,9882 | **0,0001** | 0,07 |
| `Exp B1` (Row-L2) | 36 | 4 | 16,70 / 41,08 | 0,0757 | 3,0537 | 823,44 | 0,9978 | 0,9841 | **0,0109** | 0,21 |
| `Exp B1` (Row-L2) | 36 | 6 | 8,23 / 29,66 | 0,0866 | 2,9067 | 721,86 | 0,8241 | 0,8367 | 0,0960 | 0,18 |
| `Exp B2` (6 Domain + L2) | 6 | 2 | 44,25 / 55,75 | 0,2090 | 1,8167 | 3.651,59 | 0,9919 | 0,9775 | **0,0006** | 0,06 |
| `Exp B2` (6 Domain + L2) | 6 | 3 | 24,85 / 37,85 | 0,2533 | 1,5890 | 3.854,36 | 0,9988 | 0,9944 | **0,0011** | 0,06 |
| `Exp B2` (6 Domain + L2) | 6 | 4 | 13,86 / 32,99 | 0,2782 | 1,4091 | 3.979,28 | 0,9875 | 0,9873 | **0,0089** | 0,07 |
| `Exp B2` (6 Domain + L2) | 6 | 5 | 11,67 / 29,47 | 0,3055 | 1,2650 | 4.347,30 | 0,9990 | 0,9946 | **0,0110** | 0,07 |
| **`Exp B2` (Pemenang M3)** | **6** | **6** | **11,04 / 27,29** | **0,3279** | **1,0533** | **4.680,13** | **0,9992** | **0,9948** | **0,0079** | **0,08** |
| `Exp C1` (`Var >= 0,05`) | 31 | 2 | 16,72 / 83,28 | 0,2779 | 3,2912 | 909,57 | 0,9946 | 0,9798 | 0,3994 | 0,11 |
| `Exp C1` (`Var >= 0,05`) | 31 | 4 | 5,22 / 63,53 | 0,1413 | 3,5346 | 618,52 | 0,9445 | 0,8661 | 0,4595 | 0,15 |
| `Exp C2` (`Prev + Conn`) | 28 | 2 | 13,26 / 86,74 | **0,3368** | 2,8974 | 1.059,10 | 1,0000 | 0,9671 | 0,3611 | 0,10 |
| `Exp C2` (`Prev + Conn`) | 28 | 4 | 3,02 / 67,62 | 0,2004 | 3,0101 | 776,69 | 0,9930 | 0,8484 | 0,4423 | 0,17 |
| `Exp C2` (`Prev + Conn`) | 28 | 5 | 3,00 / 63,21 | 0,1832 | 2,8637 | 738,54 | 0,9681 | 0,9646 | 0,4341 | 0,18 |
| `Exp D` (`C2 + Row-L2`) | 28 | 2 | 38,71 / 61,29 | 0,0787 | 3,0865 | 1.288,83 | 0,9982 | 0,9819 | **0,0000** | 0,06 |
| `Exp D` (`C2 + Row-L2`) | 28 | 4 | 16,80 / 40,26 | 0,0972 | 2,7504 | 1.016,25 | 0,9962 | 0,9839 | **0,0113** | 0,12 |
| `Exp D` (`C2 + Row-L2`) | 28 | 6 | 12,53 / 25,16 | 0,1083 | 2,6223 | 901,14 | 0,6932 | 0,7937 | 0,1013 | 0,14 |

![Perbandingan Silhouette, Subsample ARI, Eta-squared Total Minat, dan Ukuran Klaster Terbesar pada 6 eksperimen k=2..6](../outputs/milestone_3/figures/m3_exp_comparison_metrics.png)

*Gambar 4. Perbandingan empat indikator utama pada `k = 2..6`: Silhouette Score (kiri atas), Subsample ARI (kanan atas), bias aktivitas $\eta^2$ (kiri bawah), dan ukuran klaster terbesar (kanan bawah).*

---

## 9. Results and Discussion

### 9.1 Evaluasi Pertanyaan Eksperimental Milestone 3

1. **Apakah *feature engineering* meningkatkan performa?**  
   Ya, dan perubahannya bersifat struktural. Pada `Exp B2 (6 Domain + Row-L2, k=6)`, Silhouette naik menjadi **`0,3279`** (melampaui benchmark M2 `Exp A k=2` sebesar `0,2944` dan `Exp A k=4` sebesar `0,1884`), DBI membaik lebih dari tiga kali lipat (`3,3849 → 1,0533`), CH melonjak (`847,88 → 4.680,13`), dan stabilitas mencapai **`Seed ARI = 0,9992`** serta **`Subsample ARI = 0,9948`**. Yang paling menentukan, bias volume aktivitas $\eta^2$ menyusut **98%** dari `0,3943–0,4608` menjadi **`0,0079`**, sekaligus memecah penumpukan mayoritas dari `84,06%` menjadi `27,29%`. Pada `Exp B1` (36D), normalisasi L2 juga berhasil menekan $\eta^2$ ke `0,0001–0,0109` (`k=2..4`), namun tingginya *sparsity* di 36 dimensi membuat jarak antarprofil tetap dekat di ruang Euclidean sehingga skor Silhouette berada pada `0,0631–0,0866`.
2. **Apakah *feature selection* memberikan manfaat?**  
   Manfaat seleksi sangat bergantung pada metodenya. Seleksi variansi polos (`Exp C1`) justru menurunkan Silhouette di setiap `k` (misalnya dari `0,1884` ke `0,1413` pada `k=4`) karena membuang fitur pembentuk komunitas niche (`marching`, `abercrombie`, `hollister`, `drugs`). Sebaliknya, seleksi berbasis keterhubungan (`Exp C2`, 28 fitur) konsisten mengungguli `Exp A` maupun `Exp C1` di seluruh `k = 2..6` pada Silhouette (`0,3368` di `k=2`, `0,2004` di `k=4`), DBI (`2,5288–3,0101`), dan CH (`696,55–1.059,10`). Ketika dipadukan dengan `Row-L2` pada `Exp D`, Silhouette naik **+28,4% relatif** dibanding `Exp B1` (`0,0972` vs `0,0757` pada `k=4`), tetapi `Exp C2` tanpa normalisasi baris tetap menyisakan bias aktivitas tinggi ($\eta^2 = 0,3534\text{–}0,4423$).
3. **Apakah jumlah fitur berkurang dan model lebih sederhana?**  
   Dimensi berkurang **22,2%** pada `Exp C2`/`Exp D` (`36 → 28` fitur) dan **83,3%** pada `Exp B2` (`36 → 6` fitur domain). Waktu latih K-Means turun dari `0,18–0,23` detik pada 36D `Exp A` menjadi `0,06–0,08` detik pada 6D `Exp B2`, sementara jumlah parameter pusat klaster menyusut enam kali lipat.
4. **Apakah peningkatan terjadi secara konsisten?**  
   Pada `Exp B2`, peningkatan Silhouette (`0,2090 → 0,3279`), perbaikan DBI (`1,8167 → 1,0533`), kenaikan CH (`3.651,59 → 4.680,13`), serta penurunan dominasi klaster terbesar (`55,75% → 27,29%`) bergerak monotonik dari `k=2` hingga `k=6`, sembari mempertahankan ARI di rentang `0,9873–0,9992` dan $\eta^2 \le 0,0110$ pada seluruh nilai `k`. Perlu dicatat bahwa nilai Silhouette pada ruang `6D` tidak dapat dibandingkan secara mentah dengan ruang `36D` karena efek dimensi; oleh sebab itu, validitas pemisahan topik pada `Exp B2` dibuktikan melalui konsistensi profil 36 fitur mentah dan atribut demografis independen di bawah ini.

### 9.2 Interpretasi Enam Segmen Pemenang (`Exp B2, k=6`)

**Tabel 5.** Profil lengkap enam segmen siswa pada `Exp B2 (K-Means k=6)` (`outputs/milestone_3/tables/m3_best_cluster_profiles.csv`).

| Klaster | Segmen Minat | Jumlah (%) | Median Minat | Median Teman | Gender F / M / Unk (%) | Angkatan Dominan | Top 2 Domain (z-score) | Top 4 Kata Kunci (z-score) |
|---:|---|---:|---:|---:|---:|---:|---|---|
| 1 | Penampilan & Romantis | 1.706 (12,40%) | 6,0 | 19,0 | 83,6 / 8,6 / 7,7 | 2007 | `dom_appearance (1,21)`, `dom_risk (-0,14)` | `cute (0,76)`, `hair (0,72)`, `sexy (0,70)`, `sex (0,67)` |
| 2 | Morbid & Berisiko | 1.693 (12,30%) | 6,0 | 18,0 | 74,7 / 18,1 / 7,3 | 2007 | `dom_risk (1,72)`, `dom_appearance (0,12)` | `die (1,27)`, `death (1,04)`, `drunk (0,97)`, `drugs (0,81)` |
| 3 | Religi | 2.675 (19,44%) | 6,0 | 23,0 | 75,1 / 17,1 / 7,7 | 2008 | `dom_religion (1,36)`, `dom_sports (-0,12)` | `god (1,06)`, `church (0,95)`, `jesus (0,77)`, `bible (0,37)` |
| 4 | Olahraga | 1.520 (11,04%) | 5,0 | 21,0 | 60,7 / **32,6** / 6,7 | 2009 | `dom_sports (1,19)`, `dom_risk (-0,38)` | `basketball (0,73)`, `football (0,62)`, `sports (0,59)`, `baseball (0,55)` |
| 5 | Musik & Band | 3.755 (27,29%) | 5,0 | 20,0 | 72,7 / 20,1 / 7,2 | 2006 | `dom_music (0,85)`, `dom_sports (-0,22)` | `music (0,58)`, `band (0,54)`, `dance (0,43)`, `rock (0,39)` |
| 6 | Belanja & Merek | 2.413 (17,53%) | 6,0 | **24,0** | **85,2** / 6,7 / 8,1 | 2009 | `dom_shopping (1,33)`, `dom_sports (-0,02)` | `shopping (0,97)`, `mall (0,84)`, `hollister (0,72)`, `abercrombie (0,63)` |

Dua bukti mengukuhkan bahwa keenam segmen tersebut benar-benar memisahkan **tema minat** dan bukan intensitas mengetik:
- **Median total minat seragam (`5,0–6,0`):** Tidak ada lagi klaster yang dibedakan oleh jumlah total minat, berbeda jauh dari Milestone 2 (`median 5` vs `16–17`).
- **Validasi eksternal lewat atribut demografis yang tidak masuk input:** `Klaster 4 (Olahraga)` mencatat proporsi laki-laki **32,6%** (hampir dua kali lipat proporsi populasi `17,4%`), `Klaster 6 (Belanja & Merek)` didominasi perempuan (**85,2%**) dengan median teman tertinggi (**24 teman**), sedangkan `Klaster 2 (Morbid & Berisiko)` mencatat median teman terendah (**18 teman**).

![Heatmap z-score 36 fitur minat pada 6 klaster Exp B2](../outputs/milestone_3/figures/m3_best_model_heatmap.png)

*Gambar 5. Heatmap rata-rata z-score dari 36 fitur `log1p-scaled` pada keenam klaster `Exp B2 (k=6)`. Pola blok-diagonal yang kontras menggantikan gradien vertikal aktivitas pada Milestone 2.*

### 9.3 Interpretasi Fitur *Post-hoc* (*Zero Leakage*)

Model pengganti (*Surrogate Random Forest*) pada pembagian *holdout* 20% mampu mereproduksi penugasan klaster `Exp B2 (k=6)` dengan akurasi **`98,95%`** dan `macro-F1 = 0,9889`. Kontribusi seluruh enam domain pada *permutation importance* tersebar seimbang tanpa satu fitur pun mendominasi secara timpang, dan uji ANOVA $\eta^2$ pada 36 kata kunci `log1p` menunjukkan kata kunci utama dari setiap domain menjadi pembeda terbesar antar segmen.

**Tabel 6.** Hasil interpretasi *post-hoc* fitur pada `Exp B2 (k=6)` (`m3_posthoc_surrogate_importance.csv` dan `m3_posthoc_feature_importance.csv`).

| Peringkat | Domain (`Surrogate RF Perm. Importance`) | Mean ± Std | Kata Kunci `log1p` Teratas (ANOVA $\eta^2$) | Nilai $\eta^2$ |
|---:|---|---:|---|---:|
| 1 | `dom_religion` | 0,23269 ± 0,00435 | `god` (`dom_religion`) | 0,2808 |
| 2 | `dom_music` | 0,21845 ± 0,00330 | `die` (`dom_risk`) | 0,2269 |
| 3 | `dom_shopping` | 0,19833 ± 0,00712 | `church` (`dom_religion`) | 0,2189 |
| 4 | `dom_risk` | 0,15510 ± 0,00271 | `shopping` (`dom_shopping`) | 0,2051 |
| 5 | `dom_appearance` | 0,13970 ± 0,00356 | `mall` (`dom_shopping`) | 0,1553 |
| 6 | `dom_sports` | 0,12292 ± 0,00415 | `death` (`dom_risk`) | 0,1515 |

![Post-hoc ANOVA Eta-squared dan Surrogate RF Permutation Importance](../outputs/milestone_3/figures/m3_posthoc_feature_importance.png)

*Gambar 6. Kiri: 15 kata kunci dengan nilai ANOVA $\eta^2$ tertinggi terhadap label enam klaster pemenang. Kanan: Permutation importance keenam domain semantik pada Surrogate Random Forest (holdout 20%).*

---

## 10. Model Improvement Decision

Berdasarkan aturan seleksi multi-kriteria (`k >= 3` dan `min_cluster_pct >= 2,0%`), peringkat kandidat teratas Milestone 3 dibandingkan langsung dengan dua rujukan dari Milestone 2 pada Tabel 7.

**Tabel 7.** Peringkat kandidat teratas Milestone 3 terhadap benchmark Milestone 2.

| Peringkat / Peran | Konfigurasi | Dimensi | `k` | Silhouette | DBI | Min / Max Clust (%) | Seed ARI | Subsample ARI | $\eta^2$ Minat | Composite Score |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **#1 (Pemenang M3)** | **`Exp B2` (6 Domain + L2)** | **6** | **6** | **0,3279** | **1,0533** | **11,04 / 27,29** | **0,9992** | **0,9948** | **0,0079** | **0,9420** |
| #2 | `Exp B2` (6 Domain + L2) | 6 | 5 | 0,3055 | 1,2650 | 11,67 / 29,47 | 0,9990 | 0,9946 | 0,0110 | 0,9238 |
| #3 | `Exp B2` (6 Domain + L2) | 6 | 4 | 0,2782 | 1,4091 | 13,86 / 32,99 | 0,9875 | 0,9873 | 0,0089 | 0,8984 |
| #5 | `Exp D` (`C2 + Row-L2`) | 28 | 4 | 0,0972 | 2,7504 | 16,80 / 40,26 | 0,9962 | 0,9839 | 0,0113 | 0,7800 |
| #6 | `Exp B1` (`36D + Row-L2`) | 36 | 4 | 0,0757 | 3,0537 | 16,70 / 41,08 | 0,9978 | 0,9841 | 0,0109 | 0,7665 |
| *Ref. Silhouette #1* | `Exp C2` (`k=2`) | 28 | 2 | *0,3368* | 2,8974 | 13,26 / 86,74 | 1,0000 | 0,9671 | *0,3611* | — (hanya `k=2`) |
| *Benchmark M2* | `Exp A` (`k=2`) | 36 | 2 | 0,2944 | 3,3849 | 15,94 / 84,06 | 0,9907 | 0,9646 | 0,3943 | — (bias volume) |
| *Topik Stabil M2* | `Exp A` (`k=4`) | 36 | 4 | 0,1884 | 3,3852 | 3,01 / 67,48 | 0,9444 | 0,9449 | 0,4608 | — (bias volume) |

Meskipun `Exp C2 (k=2)` mencatat Silhouette tertinggi secara mentah (`0,3368`), konfigurasi tersebut tetap bias volume ($\eta^2 = 0,3611$) dan menumpuk `86,74%` profil dalam satu klaster. Oleh karena itu, **`Exp B2 (6 Semantic Domains + Row-L2)` dengan `KMeans (k=6, n_init=20)`** ditetapkan sebagai konfigurasi terbaik Milestone 3 (`outputs/milestone_3/features/X_m3_best_features.csv` dan `outputs/milestone_3/models/m3_best_model.joblib`). Untuk menjaga fleksibilitas riset pada tahap lanjutan, matriks `X_m3_exp_B1_l2_36d.csv` (36D) dan `X_m3_exp_D_selected_l2.csv` (28D) turut diekspor sebagai rujukan resolusi kata kunci.

---

## 11. Limitations and Next-Stage Plan

### 11.1 Keterbatasan yang Diidentifikasi

1. **Kompromi antara level domain dan resolusi sub-topik (*sub-niche*):** Agregasi ke enam domain semantik pada `Exp B2` menyatukan sub-komunitas spesifik yang terlihat di Milestone 2, seperti `marching–band` di dalam `dom_music` dan `hollister–abercrombie` di dalam `dom_shopping`.
2. **Ketergantungan Silhouette pada dimensi ruang:** Penurunan dimensi `36 → 6` memudahkan pembentukan jarak yang kompak, sehingga nilai Silhouette `6D` tidak bisa dibandingkan langsung satu banding satu dengan `36D` tanpa dukungan bukti lain (ARI, $\eta^2$, heatmap 36D, dan profil demografis).
3. **Hilangnya sinyal pada 275 profil (`Exp C2`/`Exp D`):** Membuang 8 fitur terisolasi/ultra-jarang menyebabkan `2,00%` profil aktif kehilangan seluruh entri minatnya (vektor nol).
4. **Pengelompokan domain statis berbasis definisi awal:** Setiap kata kunci dipetakan ke tepat satu domain (misalnya `dance` masuk `dom_music` dan `hair` masuk `dom_appearance`), padahal beberapa kata dapat melintasi lebih dari satu gaya hidup siswa.
5. **Sensitivitas data mentah dan evaluasi eksternal:** Validasi tetap mengandalkan metrik internal dan kestabilan partisi karena ketiadaan label; selain itu, dampak 318 baris duplikat penuh serta ~19,5% imputasi `age` belum diisolasi.

### 11.2 Rencana Pengembangan Lanjutan (Pertemuan 11–14)

| Tahap | Fokus Pekerjaan | Keterkaitan dengan Temuan Milestone 3 |
|---|---|---|
| **Pertemuan 11 (Milestone 4)** | **Advanced Models & Representations** | Mengeksplorasi pembobotan **TF-IDF**, reduksi dimensi **TruncatedSVD/UMAP**, serta **Spherical K-Means / Spectral Clustering / GMM** di atas fitur beresolusi kata kunci (`X_m3_exp_B1_l2_36d.csv` dan `X_m3_exp_D_selected_l2.csv`), lalu membandingkannya dengan benchmark 6 domain `X_m3_best_features.csv` (`Exp B2`) untuk melihat apakah *sub-niche* dapat dipulihkan tanpa memicu bias aktivitas. |
| **Pertemuan 12–13 (Milestone 5)** | **Deep Diagnostic, Error Analysis, & Sensitivity Checks** | Menganalisis profil perbatasan (*borderline*) yang memiliki skor seimbang di dua domain, menguji kepekaan hasil terhadap penghapusan baris duplikat (318 baris) dan ~19,5% imputasi `age`, serta memvalidasi profil kualitatif tiap segmen terhadap `gender`, `gradyear`, dan `NumberOffriends`. |
| **Pertemuan 14 (UAS)** | **Final Model Selection & Presentation Defense** | Menetapkan model dan jumlah klaster final dari rangkaian M1–M4, menyusun laporan final terintegrasi (10–15 halaman PDF), dan menyiapkan sesi tanya jawab serta *individual defense*. |

---

## 12. References

- Arthur, D., & Vassilvitskii, S. (2007). k-means++: The advantages of careful seeding. *Proceedings of the 18th Annual ACM-SIAM Symposium on Discrete Algorithms*, 1027–1035.
- Breiman, L. (2001). Random forests. *Machine Learning*, 45(1), 5–32.
- Caliński, T., & Harabasz, J. (1974). A dendrite method for cluster analysis. *Communications in Statistics*, 3(1), 1–27.
- Davies, D. L., & Bouldin, D. W. (1979). A cluster separation measure. *IEEE Transactions on Pattern Analysis and Machine Intelligence*, PAMI-1(2), 224–227.
- Guyon, I., & Elisseeff, A. (2003). An introduction to variable and feature selection. *Journal of Machine Learning Research*, 3, 1157–1182.
- Hubert, L., & Arabie, P. (1985). Comparing partitions. *Journal of Classification*, 2(1), 193–218.
- Jolliffe, I. T. (2002). *Principal Component Analysis* (2nd ed.). Springer.
- Lloyd, S. P. (1982). Least squares quantization in PCM. *IEEE Transactions on Information Theory*, 28(2), 129–136.
- Pedregosa, F., Varoquaux, G., Gramfort, A., Michel, V., Thirion, B., Grisel, O., et al. (2011). Scikit-learn: Machine learning in Python. *Journal of Machine Learning Research*, 12, 2825–2830.
- Rousseeuw, P. J. (1987). Silhouettes: A graphical aid to the interpretation and validation of cluster analysis. *Journal of Computational and Applied Mathematics*, 20, 53–65.
- zabihullah18. (t.t.). *Students Social Network Profile Clustering* [Dataset]. Kaggle. https://www.kaggle.com/datasets/zabihullah18/students-social-network-profile-clustering

---

## Lampiran: Daftar Berkas Hasil Eksperimen Milestone 3

| Jenis | Berkas | Isi |
|---|---|---|
| Notebook | `notebooks/milestone_3/m3_feature_engineering_selection.ipynb` | Eksekusi penuh diagnostik fitur, *engineering*, seleksi, perbandingan 30 konfigurasi, dan ekspor M4 |
| Tabel | `outputs/milestone_3/tables/m3_feature_diagnostics.csv` | Statistik lengkap 36 fitur (`prev_pct`, `log1p_var`, `max_abs_corr`, `pca_loading_score`, `corr_log1p_total_interests`) |
| Tabel | `outputs/milestone_3/tables/m3_feature_selection_summary.csv` | Ringkasan fitur dipertahankan vs dibuang pada `Exp C1` dan `Exp C2` beserta alasannya |
| Tabel | `outputs/milestone_3/tables/m3_experiment_comparison.csv` | Hasil 30 eksperimen perbandingan (`Exp A`, `B1`, `B2`, `C1`, `C2`, `D` pada `k = 2..6`) |
| Tabel | `outputs/milestone_3/tables/m3_best_cluster_profiles.csv` | Profil demografis dan minat enam klaster pemenang `Exp B2 (k=6)` |
| Tabel | `outputs/milestone_3/tables/m3_posthoc_feature_importance.csv` | Skor ANOVA $\eta^2$ *post-hoc* untuk seluruh 36 kata kunci `log1p` |
| Tabel | `outputs/milestone_3/tables/m3_posthoc_surrogate_importance.csv` | *Permutation importance* enam domain pada Surrogate Random Forest (*holdout* 20%) |
| Gambar | `outputs/milestone_3/figures/m3_feature_diagnostics.png` | Scatter *Variance Trap* dan Top 15 pendorong bias aktivitas |
| Gambar | `outputs/milestone_3/figures/m3_correlation_and_pca_loadings.png` | Top 15 pasangan korelasi `log1p` dan kontribusi PCA loading 36 fitur |
| Gambar | `outputs/milestone_3/figures/m3_before_after_engineering.png` | Norma L2 profil dan penurunan *sparsity* sebelum vs sesudah *Feature Engineering* |
| Gambar | `outputs/milestone_3/figures/m3_exp_comparison_metrics.png` | Kurva Silhouette, Subsample ARI, $\eta^2$ minat, dan Max Cluster % (`k = 2..6`) |
| Gambar | `outputs/milestone_3/figures/m3_best_model_heatmap.png` | Heatmap z-score 36 fitur minat pada enam klaster `Exp B2 (k=6)` |
| Gambar | `outputs/milestone_3/figures/m3_posthoc_feature_importance.png` | Visualisasi ANOVA $\eta^2$ dan Surrogate RF Permutation Importance |
| Fitur | `outputs/milestone_3/features/X_m3_best_features.csv` | Matriks fitur pemenang M3 (`13.762 × 6`, `Exp B2`) siap pakai untuk Milestone 4 |
| Fitur | `outputs/milestone_3/features/X_m3_exp_B1_l2_36d.csv` | Matriks fitur `36D` hasil *Row-wise L2 Normalization* untuk Milestone 4 |
| Fitur | `outputs/milestone_3/features/X_m3_exp_B2_domains_6d.csv` | Salinan eksplisit matriks `Exp B2` (6 domain + L2) |
| Fitur | `outputs/milestone_3/features/X_m3_exp_D_selected_l2.csv` | Matriks `28D` hasil seleksi `Exp C2` + *Row-wise L2 Normalization* |
| Metadata | `outputs/milestone_3/features/m3_feature_metadata.json` | Dokumentasi konfigurasi pemenang, daftar fitur dibuang, dan ringkasan metrik |
| Model | `outputs/milestone_3/models/m3_best_model.joblib` | Model benchmark Milestone 3 (`KMeans k=6, n_init=20` pada `Exp B2`) |
