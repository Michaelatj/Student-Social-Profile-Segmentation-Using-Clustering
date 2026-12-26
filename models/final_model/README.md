# Final Model Artifacts

Folder ini menyimpan artefak konfigurasi dan hasil pelatihan model akhir (`K-Means` pada representasi `Exp B2`, `k=6`, `n_init=20`, `init="k-means++"`, `random_state=42`):

- `m6_best_config.json`: konfigurasi hyperparameter terpilih dan keterangan ruang fitur.
- `m6_final_centers.npy`: koordinat 6 pusat klaster di ruang `Exp B2` (6 domain semantik + normalisasi L2 per baris), dilatih pada 80% data aktif (11.009 profil pengembangan).
- `m6_test_index.npy`: indeks 20% data uji (2.753 profil aktif) yang disisihkan sejak Milestone 6 dan dievaluasi di Milestone 7.

## Sumber dan reproduksi

Ketiga berkas ini disalin dari `outputs/milestone_6/models/`. Model akhir dapat dibangun ulang menggunakan `models/model_config.json`, pipeline `src/models.py` (`create_final_pipeline`), atau dengan menjalankan `notebooks/milestone_7/m7_final_evaluation_interpretation.ipynb`.
