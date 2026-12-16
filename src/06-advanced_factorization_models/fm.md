## Factorization Machines (FM) dengan Stochastic Gradient Descent (SGD)

**Factorization Machines (FM)** adalah algoritma *supervised learning* yang menggabungkan keunggulan **Regresi Linear** dan **Matrix Factorization**. Model ini dirancang khusus untuk menangkap interaksi antar-fitur secara efisien pada data yang sangat jarang (*sparse*), seperti matriks interaksi pengguna dan film (*user-item*) pada sistem rekomendasi.

---

## 1. Persamaan Model & Pemetaan Variabel Kode

Model FM orde-2 memprediksi nilai target $\hat{y}(\mathbf{x})$ menggunakan persamaan berikut:

$$\hat{y}(\mathbf{x}) = \underbrace{w_0 + \sum_{i=1}^{n} w_i x_i}_{\text{Bagian Linear}} + \underbrace{\sum_{i=1}^{n} \sum_{j=i+1}^{n} \langle \mathbf{v}_i, \mathbf{v}_j \rangle x_i x_j}_{\text{Bagian Interaksi Berpasangan}}$$

Berikut adalah pemetaan antara simbol matematis dengan atribut di dalam `class FactorizationMachine`:

| Simbol Matematis | Variabel dalam Kode | Penjelasan |
| :--- | :--- | :--- |
| $n$ | `self.numFeatures` | Jumlah total fitur pada vektor input $\mathbf{x}$. |
| $k$ | `self.latentDim` | Dimensi vektor laten (jumlah faktor tersembunyi untuk tiap fitur). |
| $\eta$ (*eta*) | `self.learningRate` | Laju pembelajaran yang mengatur besar langkah pembaruan bobot SGD. |
| $\lambda$ (*lambda*) | `self.regParam` | Parameter penalti regularisasi L2 untuk mencegah *overfitting*. |
| $w_0$ | `self.w0` | **Bias global** (skalar), nilai dasar prediksi saat semua fitur bernilai nol. |
| $\mathbf{w}$ ($w_i$) | `self.w` | **Vektor bobot linear** berukuran $(n,)$, mengukur pengaruh individu fitur ke-$i$. |
| $\mathbf{V}$ ($\mathbf{v}_i$) | `self.v` | **Matriks vektor laten** berukuran $(n \times k)$, merepresentasikan karakteristik fitur ke-$i$. |
| $\langle \mathbf{v}_i, \mathbf{v}_j \rangle$ | Dot product baris `self.v` | Perkalian titik antar dua vektor laten: $\sum_{f=1}^{k} v_{i,f} \cdot v_{j,f}$. |

---

## 2. Cara Kerja Metode `predict(self, x, clip)`

Menghitung interaksi berpasangan $\sum_{i=1}^{n} \sum_{j=i+1}^{n} \langle \mathbf{v}_i, \mathbf{v}_j \rangle x_i x_j$ secara langsung membutuhkan *nested loop* dengan kompleksitas waktu $\mathcal{O}(kn^2)$. Menggunakan identitas aljabar $(a + b)^2 = a^2 + b^2 + 2ab$, persamaan tersebut disederhanakan menjadi $\mathcal{O}(kn)$:

$$\sum_{i=1}^{n} \sum_{j=i+1}^{n} \langle \mathbf{v}_i, \mathbf{v}_j \rangle x_i x_j = \frac{1}{2} \sum_{f=1}^{k} \left[ \underbrace{\left(\sum_{i=1}^{n} v_{i,f} x_i\right)^2}_{\texttt{sumSquare}} - \underbrace{\sum_{i=1}^{n} v_{i,f}^2 x_i^2}_{\texttt{squareSum}} \right]$$

Alur komputasi di dalam `predict(x)`:
1. **`linearPart`:** Menghitung $w_0 + \mathbf{w} \cdot \mathbf{x}$ menggunakan `self.w0 + np.dot(self.w, x)`.
2. **`sumSquare`:** Menjumlahkan perkalian fitur dan faktor laten lalu mengkuadratkannya (`np.sum(np.dot(x, self.v)**2)`).
3. **`squareSum`:** Menghitung interaksi fitur dengan dirinya sendiri (`np.sum(np.dot(x**2, self.v**2))`).
4. **`interactionPart`:** Mengurangkan `squareSum` dari `sumSquare` lalu dikali `0.5` agar pasangan $(i, j)$ dan $(j, i)$ tidak terhitung dua kali.
5. **`np.clip`:** Saat evaluasi atau inference membatasi hasil prediksi mentah (`rawPred`) agar selalu berada dalam rentang skala rating yang valid (`1.0` hingga `5.0`).

---

## 3. Proses Pelatihan di Metode `fit(self, xTrain, yTrain, epochs)`

Metode `fit` bertugas melatih model agar tebakannya semakin akurat dari waktu ke waktu. Proses ini bekerja seperti latihan soal: model menebak jawaban untuk satu baris data, memeriksa seberapa jauh tebakannya meleset, lalu memperbaiki parameter internalnya sedikit demi sedikit (*Stochastic Gradient Descent* / SGD).

### Tujuan Pelatihan (Fungsi *Loss*)
Model berusaha membuat nilai kesalahan (*Loss*, $\mathcal{L}$) sekecil mungkin berdasarkan dua aturan:

$$\mathcal{L} = \underbrace{\frac{1}{2} \left(\hat{y}(\mathbf{x}) - y\right)^2}_{\text{1. Error Tebakan (MSE)}} + \underbrace{\frac{\lambda}{2} \left( w_0^2 + \|\mathbf{w}\|^2 + \|\mathbf{V}\|_F^2 \right)}_{\text{2. Hukuman Regularisasi L2}}$$

* **Error Tebakan (MSE):** Mengukur selisih antara tebakan model ($\hat{y}$) dan jawaban asli ($y$). Semakin besar melesetnya, semakin besar nilainya.
* **Regularisasi L2 ($\lambda$):** Berfungsi sebagai "rem" agar nilai parameter tidak membengkak terlalu besar. Ini mencegah model sekadar menghafal data latih (*overfitting*).

---

### Langkah Pembaruan Parameter (Per Satu Baris Data)
Setiap kali membaca satu baris data `x` dan label aslinya `y`, model menjalankan 5 langkah berikut secara berurutan:

1. **Hitung Selisih Tebakan (`error`):**
   $$e = \hat{y}(\mathbf{x}) - y$$
   Model menghitung seberapa meleset tebakannya. Jika $e$ positif, tebakan terlalu tinggi; jika negatif, tebakan terlalu rendah.

2. **Koreksi Nilai Dasar (`self.w0`):**
   $$w_0 \leftarrow w_0 - \eta \cdot (e + \lambda w_0)$$
   Bias global ($w_0$) adalah titik awal tebakan sebelum melihat fitur apa pun. Jika tebakan terlalu tinggi, nilai $w_0$ diturunkan sedikit sebesar kecepatan belajar ($\eta$ / *learning rate*).

3. **Pilih Fitur yang Aktif Saja (`activeIndices`):**
   Model mencari kolom fitur yang nilainya tidak nol ($x_i > 0$) menggunakan `np.where(x > 0)[0]`. Fitur yang bernilai $0$ diabaikan karena tidak memengaruhi hasil perkalian, sehingga komputasi pada data besar (*sparse*) menjadi sangat cepat.

4. **Koreksi Bobot Fitur Tunggal (`self.w[i]`):**
   $$w_i \leftarrow w_i - \eta \cdot (e \cdot x_i + \lambda w_i)$$
   Untuk setiap fitur yang aktif, bobotnya ($w_i$) disesuaikan. Semakin besar nilai input $x_i$, semakin besar tanggung jawab fitur tersebut atas kesalahan tebakan ($e$).

5. **Koreksi Vektor Interaksi (`self.v[i]`):**
   $$\mathbf{v}_i \leftarrow \mathbf{v}_i - \eta \cdot (\text{gradV} + \lambda \mathbf{v}_i)$$
   Vektor laten ($\mathbf{v}_i$) merepresentasikan kecocokan antara fitur ke-$i$ dengan fitur lainnya. Untuk memperbaruinya, model menghitung `gradV = error * x[i] * (sumVx - self.v[i] * x[i])`:
   * **`sumVx`** adalah total vektor dari **semua** fitur yang sedang aktif.
   * **`sumVx - self.v[i] * x[i]`** membuang pengaruh fitur ke-$i$ itu sendiri dari total tersebut. Hasilnya adalah pengaruh murni dari **fitur-fitur lain** ($j \neq i$) yang berpasangan dengannya.


---

## 4. Contoh Hitungan Sederhana

Misalkan kita ingin memprediksi rating **User 1** untuk **Movie A** dengan $n = 2$ fitur aktif (`x = [1, 1]`) dan dimensi laten $k = 2$:
* **Parameter terlatih:**
  * Bias global: $w_0 = 3.0$
  * Bobot linear: $\mathbf{w} = [0.5, 0.4]$
  * Vektor laten: $\mathbf{v}_{\text{User 1}} = [0.8, 0.2]$ dan $\mathbf{v}_{\text{Movie A}} = [0.9, 0.5]$

**Langkah Perhitungan:**

$$\hat{y}(\mathbf{x}) = \underbrace{w_0 + \sum_{i=1}^{n} w_i x_i}_{\text{Bagian Linear}} + \underbrace{\sum_{i=1}^{n} \sum_{j=i+1}^{n} \langle \mathbf{v}_i, \mathbf{v}_j \rangle x_i x_j}_{\text{Bagian Interaksi Berpasangan}}$$

$$\sum_{i=1}^{n} \sum_{j=i+1}^{n} \langle \mathbf{v}_i, \mathbf{v}_j \rangle x_i x_j = \frac{1}{2} \sum_{f=1}^{k} \left[ \underbrace{\left(\sum_{i=1}^{n} v_{i,f} x_i\right)^2}_{\texttt{sumSquare}} - \underbrace{\sum_{i=1}^{n} v_{i,f}^2 x_i^2}_{\texttt{squareSum}} \right]$$

1. **`linearPart`:**
   $$3.0 + (0.5 \times 1) + (0.4 \times 1) = 3.9$$
2. **`interactionPart`:**
   * `sumSquare`: $(0.8 + 0.9)^2 + (0.2 + 0.5)^2 = 1.7^2 + 0.7^2 = 2.89 + 0.49 = 3.38$
   * `squareSum`: $(0.8^2 + 0.9^2) + (0.2^2 + 0.5^2) = (0.64 + 0.81) + (0.04 + 0.25) = 1.74$
   * Hasil interaksi: $0.5 \times (3.38 - 1.74) = 0.82$
3. **Prediksi Akhir (`np.clip`):**
   $$\text{rawPred} = 3.9 + 0.82 = 4.72 \rightarrow \text{clip}(4.72, 1.0, 5.0) = \mathbf{4.72}$$

---

## 5. Aplikasi Factorization Machines (FM)

Factorization Machines (FM) dapat digunakan pada berbagai sistem rekomendasi dan prediksi yang memanfaatkan interaksi antar-fitur, terutama pada dataset dengan karakteristik *sparse*:

1. **Rekomendasi Film:** Memperkirakan rating pengguna terhadap film berdasarkan interaksi pengguna–film. Pada konfigurasi MovieLens ini, model memprediksi rating dalam rentang **1–5** menggunakan kombinasi bobot linear dan faktor laten.
2. **Rekomendasi Produk E-Commerce:** Memprediksi preferensi pengguna terhadap produk berdasarkan interaksi antara pengguna, produk, kategori, dan atribut lainnya.
3. **Rekomendasi Konten Digital:** Memperkirakan ketertarikan pengguna terhadap musik, video, atau artikel dengan mempelajari interaksi antara pengguna, konten, dan fitur kontekstual.
4. **Prediksi Klik Iklan (*Click-Through Rate*):** Memperkirakan kemungkinan pengguna mengklik iklan berdasarkan interaksi antara profil pengguna, karakteristik iklan, dan konteks penayangan.

---

## 6. Kelebihan dan Kekurangan Factorization Machines

| Kelebihan (*Pros*) | Kekurangan (*Cons*) |
| :--- | :--- |
| **Sangat Efisien pada Data Sparse:** Mampu mempelajari interaksi fitur meskipun dua fitur belum pernah muncul bersamaan di data latih (berkat vektor laten $\mathbf{v}_i$). | **Hanya Menangkap Interaksi Orde-2:** Secara standar hanya memodelkan interaksi berpasangan ($x_i x_j$), kurang optimal untuk pola non-linear tingkat tinggi seperti *Deep Neural Networks*. |
| **Kompleksitas Waktu Linear $\mathcal{O}(kn)$:** Trik aljabar membuat proses prediksi dan pelatihan jauh lebih cepat dibanding regresi polinomial standar $\mathcal{O}(n^2)$. | **Sensitif terhadap Hiperparameter:** Performa sangat bergantung pada pemilihan `learningRate` ($\eta$), `regParam` ($\lambda$), dan `latentDim` ($k$). |
| **Fleksibel untuk Berbagai Fitur:** Tidak terbatas pada *user-item* saja; dapat menggabungkan fitur kategorikal (*one-hot*) dan fitur numerik (umur, waktu, harga) secara bersamaan. | **Rentan Overfitting pada Dataset Kecil:** Jika jumlah data latih terlalu sedikit dibanding ukuran matriks $\mathbf{V}$, model mudah menghafal data tanpa regularisasi yang kuat. |
