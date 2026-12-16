# Advanced Factorization Models

Pada sistem rekomendasi dan prediksi klik iklan (_CTR Prediction_), data biasanya berbentuk matriks yang sangat jarang (_sparse_). Model regresi biasa gagal menangkap interaksi antar fitur pada data seperti ini. Dua algoritma paling populer untuk mengatasi masalah ini adalah **Factorization Machines (FM)** dan **Field-aware Factorization Machines (FFM)**.

[Implementasi](advanced_factorization_models.ipynb)

## Daftar Algoritma

- **Factorization Machines (FM)** menggunakan representasi vektor laten untuk mempelajari interaksi pasangan fitur melalui perkalian titik (_dot product_), serta memodelkan kontribusi individual setiap fitur.

  - [Dokumentasi](fm_doc.ipynb)

- **Field-aware Factorization Machines (FFM)** memperluas FM dengan mempertimbangkan kelompok fitur (_field_) dan menggunakan vektor laten yang berbeda berdasarkan field dari fitur pasangannya untuk mempelajari interaksi antar fitur secara lebih spesifik.

  - [Dokumentasi](ffm_doc.ipynb)

Kedua model diimplementasikan menggunakan Pure NumPy untuk mempelajari interaksi antar fitur dalam sistem rekomendasi. FM menggunakan satu vektor laten untuk setiap fitur, sedangkan FFM menggunakan vektor laten yang disesuaikan dengan field dari fitur pasangannya.
