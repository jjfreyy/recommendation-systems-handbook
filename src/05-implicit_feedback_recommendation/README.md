# Sistem Rekomendasi Implicit Feedback

**Implicit feedback** menebak minat pengguna dari perilaku tidak langsung seperti jumlah klik, lama menonton, atau riwayat pembelian, bukan dari rating bintang.

[Implementasi](implicit_feedback_recommendation.ipynb)

## Daftar Algoritma

- **Alternating Least Squares (ALS)** menggunakan pendekatan _Matrix Factorization_ dengan bobot tingkat kepercayaan (_confidence_) untuk mempelajari representasi laten pengguna dan item. Model mengoptimalkan faktor laten pengguna dan item secara bergantian untuk memprediksi preferensi pengguna.

  - [Dokumentasi](als_doc.ipynb)
- **Bayesian Personalized Ranking (BPR)** menggunakan pendekatan _Pairwise Ranking_ untuk mempelajari preferensi relatif pengguna terhadap item. Model mengoptimalkan peringkat dengan mendorong item yang telah diinteraksikan pengguna memiliki skor lebih tinggi dibandingkan item yang belum diinteraksikan.

  - [Dokumentasi](bpr_doc.ipynb)

Kedua model diimplementasikan menggunakan Pure NumPy untuk menghasilkan rekomendasi berdasarkan data interaksi pengguna–item. ALS menggunakan bobot tingkat kepercayaan dalam mempelajari preferensi pengguna, sedangkan BPR mengoptimalkan peringkat relatif antaritem.
