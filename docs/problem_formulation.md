# Problem Formulation

## Latar Belakang dan Masalah

Profil media sosial siswa memuat jejak minat (olahraga, musik, belanja, religi, penampilan/romantis, dan perilaku berisiko), namun **tidak memiliki label kebenaran (*ground-truth labels*)**. Tantangan utamanya adalah mengelompokkan profil siswa menjadi segmen-segmen berdasarkan pola minat sehingga setiap segmen stabil, bebas bias keaktifan (tidak sekadar memisahkan siswa yang banyak menulis vs sedikit menulis kata kunci), dan mudah dijelaskan.

## Tujuan dan Pertanyaan Proyek

1. **Representasi dan model:** Representasi fitur dan algoritma clustering mana yang menghasilkan segmen paling stabil, seimbang, bebas bias keaktifan, dan sesuai tujuan segmentasi?
2. **Karakter segmen:** Seperti apa profil minat (lift kata kunci dan domain) serta karakteristik atribut demografis tiap segmen yang terbentuk?
3. **Ketahanan model:** Seberapa kuat dan tahan segmen terhadap perubahan *random seed*, ukuran data latih, *noise* hitungan, dan penghapusan domain?

## Strategi Evaluasi

Karena tidak ada label kebenaran, keberhasilan proyek tidak diukur dengan akurasi, melainkan dengan:

- **Silhouette Score** (lebih tinggi lebih baik) — diukur di dua ruang pembanding bersama (`6D` Exp B2 dan `36D` `log1p+L2`) saat membandingkan model lintas representasi.
- **Davies-Bouldin Index** (lebih rendah lebih baik).
- **Calinski-Harabasz Index** (lebih tinggi lebih baik; hanya dibandingkan pada jumlah data yang sama).
- **Ukuran klaster terkecil** (≥ `5%` untuk menghindari klaster degeneratif).
- **Stabilitas (Adjusted Rand Index / ARI)** antar *random seed*, subsampel, atau *fold* (mendekati `1`).
- **Bias keaktifan (`eta²` terhadap total minat)** (lebih rendah lebih baik; menghindari klaster yang hanya mencerminkan volume posting/kata kunci).
