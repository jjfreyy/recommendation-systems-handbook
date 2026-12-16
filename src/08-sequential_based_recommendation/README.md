# Sequential-Based Recommendation Models

Pada sistem rekomendasi modern, urutan interaksi pengguna seperti _clicks_, _views_, dan _purchases_ dapat digunakan untuk mempelajari perubahan preferensi pengguna dari waktu ke waktu. Model klasik seperti _Collaborative Filtering_ dan _Matrix Factorization_ memodelkan interaksi pengguna–item tanpa mempertimbangkan urutan temporal. Model rekomendasi sekuensial memperluas pendekatan ini dengan mempelajari pola dan dependensi antaritem berdasarkan riwayat interaksi pengguna.

## Daftar Algoritma

- **Self-Attentive Sequential Recommendation (SASRec)** menggabungkan mekanisme _Causal Self-Attention_ untuk menangkap dependensi antaritem berdasarkan interaksi saat ini dan sebelumnya dengan _Point-Wise Feed-Forward Network_ (FFN) untuk mempelajari representasi nonlinier dari fitur laten.

  - [Dokumentasi](sasrec_doc.ipynb)
  - [Implementasi](sasrec.ipynb)

- **Bidirectional Encoder Representations from Transformers for Sequential Recommendation (BERT4Rec)** menggunakan mekanisme _Bidirectional Multi-Head Self-Attention_ dan _Position-Wise Feed-Forward Network_ (PFFN) untuk mempelajari dependensi antaritem dari kedua arah dalam sekuens interaksi pengguna. Model ini menggunakan pendekatan _Cloze Task_ selama pelatihan dengan menyembunyikan sebagian item secara acak dan memprediksi item tersebut berdasarkan konteks interaksi yang tersedia.

  - [Dokumentasi](bert4rec_doc.ipynb)
  - [Implementasi](bert4rec.ipynb)

Kedua model ini diimplementasikan menggunakan PyTorch dan dilatih pada dataset MovieLens untuk memprediksi item berikutnya berdasarkan urutan kronologis interaksi pengguna. SASRec menggunakan representasi kontekstual pada posisi terakhir, sedangkan BERT4Rec menambahkan token `[MASK]` pada akhir sekuens untuk memprediksi item berikutnya.
