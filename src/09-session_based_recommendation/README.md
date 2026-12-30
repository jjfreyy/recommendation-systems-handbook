# Session-Based Recommendation Models

Pada sistem rekomendasi modern, urutan interaksi pengguna seperti _clicks_, _views_, dan _purchases_ dapat digunakan untuk mempelajari pola perilaku dan perubahan preferensi pengguna dalam suatu sesi. Model klasik seperti _Collaborative Filtering_ dan _Matrix Factorization_ memodelkan interaksi pengguna–item tanpa mempertimbangkan urutan temporal. Model rekomendasi berbasis sesi memperluas pendekatan ini dengan mempelajari pola dan dependensi antaritem berdasarkan urutan interaksi dalam suatu sesi, tanpa memerlukan identitas pengguna secara eksplisit.

## Daftar Algoritma

- **Gated Recurrent Unit for Recommendation (GRU4Rec)** menggunakan mekanisme _Gated Recurrent Unit_ (GRU) untuk mempelajari dependensi antaritem secara berurutan melalui _Reset Gate_ dan _Update Gate_. Model ini mempertahankan informasi interaksi sebelumnya dalam _Hidden State_ dan memperbaruinya setiap kali menerima interaksi baru. Selama pelatihan, model menggunakan pendekatan _Session-Parallel Mini-Batches_, _In-Batch Negative Sampling_, dan _Bayesian Personalized Ranking_ (BPR) untuk mengoptimalkan peringkat item positif terhadap item negatif.

  - [Dokumentasi](gru4rec_doc.ipynb)
  - [Implementasi](gru4rec.ipynb)

- **Session-Based Recommendation with Graph Neural Networks (SR-GNN)** merepresentasikan setiap sesi sebagai graf berarah, dengan item sebagai node dan transisi antaritem sebagai edge. Model ini menggunakan _Gated Graph Neural Network_ (GGNN) untuk mempelajari dependensi antaritem melalui agregasi informasi dari node tetangga. Mekanisme _Attention_ digunakan untuk membentuk _Global Session Representation_, yang kemudian digabungkan dengan _Local Session Representation_ untuk menghasilkan _Hybrid Session Representation_. Selama pelatihan, model menggunakan _Cross-Entropy Loss_ untuk mengoptimalkan prediksi item berikutnya.

  - [Dokumentasi](srgnn_doc.ipynb)
  - [Implementasi](srgnn.ipynb)

Kedua model diimplementasikan menggunakan PyTorch dan dilatih pada dataset MovieLens untuk memprediksi item berikutnya berdasarkan urutan kronologis interaksi pengguna. Pada implementasi ini, setiap riwayat interaksi pengguna diperlakukan sebagai satu sesi. GRU4Rec menggunakan representasi _Hidden State_ pada langkah waktu terakhir, sedangkan SR-GNN menggunakan _Hybrid Session Representation_ untuk menghitung skor prediksi terhadap seluruh kandidat item dan menghasilkan rekomendasi item berikutnya.
