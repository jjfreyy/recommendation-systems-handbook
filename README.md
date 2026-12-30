# Recommendation Systems Handbook

Repositori ini berisi kumpulan implementasi algoritma **Sistem Rekomendasi** yang ditulis menggunakan Python (`3.12.13`) dan Jupyter Notebook. Proyek ini dirancang sebagai bahan pembelajaran dan referensi praktis dengan penjelasan konsep, notasi matematika, contoh perhitungan sederhana, serta visualisasi hasil.

> **Status Proyek:** 🚧 _Sedang dalam pengembangan aktif — algoritma baru akan terus ditambahkan secara bertahap._

---

## 📂 Struktur Proyek

<pre style="font-size: 16px; line-height: 1.6;">
├── <a href="src/">src/</a>
│   ├── <a href="src/01-popularity_based.ipynb">01-popularity_based.ipynb</a>
│   ├── <a href="src/02-content_based_filtering.ipynb">02-content_based_filtering.ipynb</a>
│   ├── <a href="src/03-collaborative_filtering.ipynb">03-collaborative_filtering.ipynb</a>
│   ├── <a href="src/04-matrix_factorization.ipynb">04-matrix_factorization.ipynb</a>
│   ├── <a href="src/05-implicit_feedback_recommendation/">05-implicit_feedback_recommendation/</a>
│   │   ├── <a href="src/05-implicit_feedback_recommendation/implicit_feedback_recommendation.ipynb">implicit_feedback_recommendation.ipynb</a>
│   │   ├── <a href="src/05-implicit_feedback_recommendation/als_doc.ipynb">als_doc.ipynb</a>
│   │   ├── <a href="src/05-implicit_feedback_recommendation/bpr_doc.ipynb">bpr_doc.ipynb</a>
│   │   └── <a href="src/05-implicit_feedback_recommendation/README.md">README.md</a>
│   ├── <a href="src/06-advanced_factorization_models/">06-advanced_factorization_models/</a>
│   │   ├── <a href="src/06-advanced_factorization_models/advanced_factorization_models.ipynb">advanced_factorization_models.ipynb</a>
│   │   ├── <a href="src/06-advanced_factorization_models/fm_doc.ipynb">fm_doc.ipynb</a>
│   │   ├── <a href="src/06-advanced_factorization_models/ffm_doc.ipynb">ffm_doc.ipynb</a>
│   │   └── <a href="src/06-advanced_factorization_models/README.md">README.md</a>
│   ├── <a href="src/07-deep_learning_based_recommendation/">07-deep_learning_based_recommendation/</a>
│   │   ├── <a href="src/07-deep_learning_based_recommendation/neumf.ipynb">neumf.ipynb</a>
│   │   ├── <a href="src/07-deep_learning_based_recommendation/neumf_doc.ipynb">neumf_doc.ipynb</a>
│   │   ├── <a href="src/07-deep_learning_based_recommendation/deepfm.ipynb">deepfm.ipynb</a>
│   │   ├── <a href="src/07-deep_learning_based_recommendation/deepfm_doc.ipynb">deepfm_doc.ipynb</a>
│   │   └── <a href="src/07-deep_learning_based_recommendation/README.md">README.md</a>
│   ├── <a href="src/08-sequential_based_recommendation/">08-sequential_based_recommendation/</a>
│   │   ├── <a href="src/08-sequential_based_recommendation/sasrec.ipynb">sasrec.ipynb</a>
│   │   ├── <a href="src/08-sequential_based_recommendation/sasrec_doc.ipynb">sasrec_doc.ipynb</a>
│   │   ├── <a href="src/08-sequential_based_recommendation/bert4rec.ipynb">bert4rec.ipynb</a>
│   │   ├── <a href="src/08-sequential_based_recommendation/bert4rec_doc.ipynb">bert4rec_doc.ipynb</a>
│   │   └── <a href="src/08-sequential_based_recommendation/README.md">README.md</a>
│   ├── <a href="src/09-session_based_recommendation/">09-session_based_recommendation/</a>
│   │   ├── <a href="src/09-session_based_recommendation/gru4rec.ipynb">gru4rec.ipynb</a>
│   │   ├── <a href="src/09-session_based_recommendation/gru4rec_doc.ipynb">gru4rec_doc.ipynb</a>
│   │   ├── <a href="src/09-session_based_recommendation/srgnn.ipynb">srgnn.ipynb</a>
│   │   ├── <a href="src/09-session_based_recommendation/srgnn_doc.ipynb">srgnn_doc.ipynb</a>
│   │   └── <a href="src/09-session_based_recommendation/README.md">README.md</a>
│   └── <a href="src/utils/">utils/</a> # Modul utilitas bersama untuk notebook 07, 08, dan 09
│       ├── <a href="src/utils/__init__.py">__init__.py</a>
│       └── <a href="src/utils/ranking_metrics.py">ranking_metrics.py</a> # Modul evaluasi metrik ranking
├── <a href=".gitignore">.gitignore</a>
├── <a href="r.txt">r.txt</a> # Daftar dependensi Python
└── <a href="README.md">README.md</a>
</pre>

---

## 🧠 Daftar Algoritma

1. **[Popularity-Based Recommendation](src/01-popularity_based.ipynb)**: _Most Popular_, _Average Rating_, _Weighted Rating_, dan _Time-Decay Popularity_.
2. **[Content-Based Filtering](src/02-content_based_filtering.ipynb)**: TF-IDF & _Cosine Similarity_.
3. **[Collaborative Filtering](src/03-collaborative_filtering.ipynb)**: _User-Based CF_ dan _Weighted Average_.
4. **[Matrix Factorization](src/04-matrix_factorization.ipynb)**: _Funk SVD_ (SGD) & _NMF_ menggunakan _Pure NumPy_.
5. **[Implicit Feedback Recommendation](src/05-implicit_feedback_recommendation/)**: _Weighted Alternating Least Squares (ALS)_ & _Bayesian Personalized Ranking (BPR)_ menggunakan _Pure NumPy_.
6. **[Advanced Factorization Models](src/06-advanced_factorization_models/)**: _Factorization Machines (FM)_ & _Field-aware Factorization Machines (FFM)_ menggunakan _Pure NumPy_.
7. **[Deep Learning-Based Recommendation](src/07-deep_learning_based_recommendation/)**: _Neural Collaborative Filtering (NCF)_ dengan arsitektur _Neural Matrix Factorization (NeuMF)_ & _Deep Factorization Machine (DeepFM)_.
8. **[Sequential-Based Recommendation](src/08-sequential_based_recommendation/)**: _Self-Attentive Sequential Recommendation (SASRec)_ dengan mekanisme _Causal Self-Attention_ & _BERT4Rec_ dengan mekanisme _Bidirectional Multi-Head Self-Attention_ dan pendekatan _Cloze Task_ untuk memprediksi item berikutnya berdasarkan urutan interaksi pengguna.
9. **[Session-Based Recommendation](src/09-session_based_recommendation/)**: _Gated Recurrent Unit for Recommendation (GRU4Rec)_ dengan mekanisme _Reset Gate_ dan _Update Gate_, serta pendekatan _Session-Parallel Mini-Batches_, _In-Batch Negative Sampling_, dan _Bayesian Personalized Ranking (BPR)_ & _Session-Based Recommendation with Graph Neural Networks (SR-GNN)_ dengan pendekatan _Directed Session Graph_, _Gated Graph Neural Network (GGNN)_, dan mekanisme _Attention_ untuk membentuk _Hybrid Session Representation_ dalam memprediksi item berikutnya berdasarkan urutan interaksi dalam suatu sesi.

---

---

## 🚀 Cara Menjalankan Proyek

### 1. Kloning Repositori

```bash
git clone https://github.com/jjfreyy/recommendation-systems-handbook.git
cd recommendation-systems-handbook
```

### 2. Instal Miniconda & Buat _Environment_ (Python 3.12.13)

Pastikan **Miniconda** sudah terinstal di sistem Anda (unduh melalui [dokumentasi resmi Miniconda](https://www.anaconda.com/docs/getting-started/miniconda/main) jika belum terpasang), lalu jalankan perintah berikut untuk membuat dan mengaktifkan _environment_:

```bash
conda create -n recsys python=3.12.13 -y
conda activate recsys
```

### 3. Instal Dependensi

```bash
python -m pip install -r r.txt
```

### 4. Instal PyTorch dengan CUDA (Direkomendasikan)

Untuk komputer dengan **GPU NVIDIA** dan driver yang kompatibel, instal PyTorch dengan dukungan **CUDA 13.2**:

```bash
python -m pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cu132
```

Sebagai alternatif, PyTorch 2.15.0 juga menyediakan build **CUDA 13.4**:

```bash
python -m pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cu134
```

Pilih **salah satu** perintah di atas. Periksa opsi yang sesuai untuk sistem lain melalui [panduan instalasi resmi PyTorch](https://pytorch.org/get-started/locally/). Pastikan driver GPU NVIDIA mendukung runtime CUDA yang dipilih.

Verifikasi apakah PyTorch mendeteksi GPU:

```bash
python -c "import torch; print('PyTorch:', torch.__version__); print('CUDA:', torch.version.cuda); print('GPU available:', torch.cuda.is_available()); print('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'Tidak tersedia')"
```

Jika `GPU available: True`, notebook dapat menjalankan model pada GPU melalui `device = 'cuda'`.

### 5. Buka Jupyter Notebook

Buka folder `src/` menggunakan VS Code, JupyterLab, atau Jupyter Notebook, lalu pilih kernel Python **`recsys`** sebelum menjalankan sel kode.

### 6. Alternatif GPU Cloud: Google Colab atau Kaggle

> **Catatan:** Pelatihan model _deep learning_ seperti NeuMF dapat dijalankan di CPU, tetapi penggunaan **GPU direkomendasikan**, terutama untuk dataset yang lebih besar atau eksperimen berulang. Jika tidak memiliki GPU NVIDIA yang kompatibel, gunakan layanan notebook berbasis cloud berikut.

- **[Google Colab](https://colab.research.google.com/)**: Buka atau impor notebook dari GitHub, kemudian pilih **Runtime → Change runtime type → Hardware accelerator → GPU**.
- **[Kaggle Notebooks](https://www.kaggle.com/code)**: Buat atau impor notebook, kemudian pilih **Settings → Accelerator → GPU**.

Kedua layanan menyediakan opsi GPU sesuai ketersediaan dan batas pemakaian. Lingkungan cloud biasanya sudah memiliki PyTorch; jalankan pemeriksaan `torch.cuda.is_available()` terlebih dahulu sebelum menginstal ulang paket.
