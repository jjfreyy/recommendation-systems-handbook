# Deep Learning-Based Recommendation Models

Pada sistem rekomendasi modern, sinyal umpan balik implisit seperti _clicks_, _views_, dan _purchases_ dapat digunakan untuk mempelajari preferensi pengguna. Model klasik seperti _Matrix Factorization_ mengukur kecocokan pengguna dan item melalui perkalian titik (_dot product_) antarvektor laten. Jaringan saraf memperluas pendekatan ini dengan mempelajari hubungan nonlinier dari interaksi pengguna, item, dan fitur lainnya.

## Daftar Algoritma

- **Neural Collaborative Filtering (NCF)** dengan arsitektur **Neural Matrix Factorization (NeuMF)** menggabungkan _Generalized Matrix Factorization_ (GMF) dan _Multi-Layer Perceptron_ (MLP) untuk memodelkan interaksi pengguna–item.

  - [Dokumentasi](neumf_doc.ipynb)
  - [Implementasi](neumf.ipynb)

- **Deep Factorization Machine (DeepFM)** menggabungkan _Factorization Machine_ (FM) untuk menangkap kontribusi individual dan interaksi pasangan fitur dengan _Deep Neural Network_ (DNN) untuk mempelajari hubungan nonlinier dari embedding yang sama.

  - [Dokumentasi](deepfm_doc.ipynb)
  - [Implementasi](deepfm.ipynb)

Kedua model diimplementasikan menggunakan PyTorch dan dilatih pada MovieLens untuk memprediksi preferensi biner yang dibentuk dari rating pengguna.
