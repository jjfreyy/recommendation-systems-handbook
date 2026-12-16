## Bayesian Personalized Ranking (BPR)

Berbeda dengan **ALS** yang menebak skor absolut ($1$ atau $0$) per item (_pointwise_), **Bayesian Personalized Ranking (BPR)** dari Rendle dkk. (2009) berfokus pada **urutan peringkat berpasangan (_pairwise ranking_)**.

Ide utamanya sederhana: jika pengguna $u$ pernah berinteraksi dengan item $i$ (_positif_) tetapi belum pernah berinteraksi dengan item $j$ (_negatif_), maka skor prediksi item $i$ harus lebih tinggi daripada item $j$ ($\hat{x}_{ui} > \hat{x}_{uj}$).

---

### 1. Rumus Matematis & Aturan Pembaruan (SGD Update Rules)

**A. Selisih Skor Prediksi Pasangan ($\hat{x}_{uij}$)**
$$\hat{x}_{uij} = \hat{x}_{ui} - \hat{x}_{uj} = x_u^T y_i - x_u^T y_j = x_u^T (y_i - y_j)$$

**B. Fungsi Objektif (BPR-Opt Loss)**
Kita ingin memaksimalkan peluang bahwa item positif unggul atas item negatif menggunakan fungsi sigmoid $\sigma(z) = \frac{1}{1 + e^{-z}}$, atau setara dengan meminimalkan _loss_ berikut:
$$\mathcal{L}_{\text{BPR}} = -\sum_{(u, i, j) \in D_S} \ln \sigma(\hat{x}_{uij}) + \lambda \left( \|x_u\|^2 + \|y_i\|^2 + \|y_j\|^2 \right)$$

**C. Aturan Pembaruan Stochastic Gradient Descent (SGD)**
Untuk setiap sampel acak $(u, i, j)$, hitung gradien sigmoid $g_{uij} = \frac{e^{-\hat{x}_{uij}}}{1 + e^{-\hat{x}_{uij}}} = 1 - \sigma(\hat{x}_{uij})$, lalu perbarui vektor:

- **Perbarui Vektor User ($x_u$):**
  $$x_u \leftarrow x_u + \eta \left( g_{uij} \cdot (y_i - y_j) - \lambda x_u \right)$$
- **Perbarui Vektor Item Positif ($y_i$):**
  $$y_i \leftarrow y_i + \eta \left( g_{uij} \cdot x_u - \lambda y_i \right)$$
- **Perbarui Vektor Item Negatif ($y_j$):**
  $$y_j \leftarrow y_j + \eta \left( g_{uij} \cdot (-x_u) - \lambda y_j \right)$$

---

### 2. Penjelasan Lengkap Setiap Simbol

- **$D_S$**: Himpunan seluruh pasangan latihan $(u, i, j)$, di mana pengguna $u$ menyukai item $i$ ($r_{ui} > 0$) dan belum berinteraksi dengan item $j$ ($r_{uj} = 0$).
- **$x_u$**: Vektor fitur tersembunyi (_latent factor_) milik pengguna $u$ berukuran $(k,)$.
- **$y_i$**: Vektor fitur tersembunyi milik item **positif** $i$ (pernah diklik/ditonton).
- **$y_j$**: Vektor fitur tersembunyi milik item **negatif** $j$ (belum pernah diklik/ditonton).
- **$\hat{x}_{ui} = x_u^T y_i$**: Skor prediksi preferensi pengguna $u$ terhadap item positif $i$.
- **$\hat{x}_{uj} = x_u^T y_j$**: Skor prediksi preferensi pengguna $u$ terhadap item negatif $j$.
- **$\hat{x}_{uij}$**: Selisih skor antara item positif dan item negatif ($\hat{x}_{ui} - \hat{x}_{uj}$).
- **$e$**: Bilangan Euler ($\approx 2.718$), konstanta matematika yang menjadi basis fungsi eksponensial alami.
- **$\sigma(z)$**: Fungsi aktivasi Sigmoid $\frac{1}{1 + e^{-z}}$ yang mengubah selisih skor menjadi probabilitas antara $0$ hingga $1$.
- **$\ln$**: Logaritma natural (logaritma dengan basis $e$). Dalam fungsi _loss_ ($-\ln \sigma(\hat{x}_{uij})$), fungsi ini mengubah probabilitas menjadi skor penalti error positif: nilainya mendekati $0$ jika tebakan urutan sudah benar ($\sigma \to 1$), dan melonjak sangat besar jika tebakan keliru ($\sigma \to 0$).
- **$g_{uij}$**: Besar gradien kesalahan urutan ($1 - \sigma(\hat{x}_{uij})$). Nilainya mendekati $1$ jika model salah mengurutkan ($\hat{x}_{ui} < \hat{x}_{uj}$), dan mendekati $0$ jika urutan sudah benar.
- **$\eta$ (Eta)**: _Learning rate_ yang mengatur seberapa besar langkah pembaruan vektor pada setiap iterasi SGD.
- **$\lambda$ (Lambda)**: Parameter regularisasi untuk mencegah _overfitting_.

---

### 3. Contoh Perhitungan Manual (1 Langkah SGD)

Misalkan kita memiliki **1 fitur tersembunyi ($k = 1$)**, _learning rate_ **$\eta = 0.1$**, dan regularisasi **$\lambda = 0.01$**.
Diambil satu sampel pasangan untuk **User 7**:

- Item positif ($i$): **Romance** dengan vektor awal $y_i = 0.4$.
- Item negatif ($j$): **Sci-Fi** dengan vektor awal $y_j = 0.6$.
- Vektor awal **User 7**: $x_u = 0.5$.

**Langkah 1: Hitung Selisih Skor ($\hat{x}_{uij}$)**
$$\hat{x}_{ui} = 0.5 \times 0.4 = 0.20, \qquad \hat{x}_{uj} = 0.5 \times 0.6 = 0.30$$
$$\hat{x}_{uij} = 0.20 - 0.30 = \mathbf{-0.10}$$
_(Model masih keliru karena skor item negatif Sci-Fi lebih tinggi daripada item positif Romance)._

**Langkah 2: Hitung Probabilitas Sigmoid & Gradien ($g_{uij}$)**
$$\sigma(-0.10) = \frac{1}{1 + e^{0.10}} \approx 0.475$$
$$g_{uij} = 1 - 0.475 = \mathbf{0.525}$$

**Langkah 3: Perbarui Vektor $x_u$, $y_i$, dan $y_j$**

1. **User ($x_u$):**

$$x_u \leftarrow 0.5 + 0.1 \big( 0.525 \times (0.4 - 0.6) - 0.01(0.5) \big) = 0.5 + 0.1(-0.110) = \mathbf{0.489}$$

2. **Item Positif Romance ($y_i$):**

$$y_i \leftarrow 0.4 + 0.1 \big( 0.525 \times 0.5 - 0.01(0.4) \big) = 0.4 + 0.1(0.2585) = \mathbf{0.426} \quad \text{(skor naik)}$$

3. **Item Negatif Sci-Fi ($y_j$):**

$$y_j \leftarrow 0.6 + 0.1 \big( 0.525 \times (-0.5) - 0.01(0.6) \big) = 0.6 + 0.1(-0.2685) = \mathbf{0.573} \quad \text{(skor turun)}$$

Setelah 1 langkah, nilai **Romance naik** ($0.4 \to 0.426$) dan **Sci-Fi turun** ($0.6 \to 0.573$) sehingga peringkat item positif perlahan menyalip item negatif.

**Langkah 4: Hitung Nilai Error / BPR Loss ($\mathcal{L}_{\text{BPR}}$)**

Kita mengevaluasi seberapa besar kesalahan model pada pasangan $(u, i, j)$ menggunakan fungsi objektif BPR:

$$\mathcal{L}_{\text{BPR}} = -\ln \sigma(\hat{x}_{uij}) + \lambda \left( \|x_u\|^2 + \|y_i\|^2 + \|y_j\|^2 \right)$$

1. **Hitung Suku Error Peringkat ($-\ln \sigma(\hat{x}_{uij})$):**
   Dari Langkah 2 didapat $\sigma(-0.10) \approx 0.475$:
   $$-\ln(0.475) \approx -(-0.744) = \mathbf{0.744}$$

2. **Hitung Suku Penalti Regularisasi ($\lambda \left( \|x_u\|^2 + \|y_i\|^2 + \|y_j\|^2 \right)$):**
   Gunakan nilai vektor sebelum pembaruan ($x_u = 0.5$, $y_i = 0.4$, $y_j = 0.6$) dan $\lambda = 0.01$:
   $$0.01 \times \left( 0.5^2 + 0.4^2 + 0.6^2 \right) = 0.01 \times (0.25 + 0.16 + 0.36) = 0.01 \times 0.77 = \mathbf{0.0077}$$

3. **Jumlahkan Total BPR Loss:**
   $$\mathcal{L}_{\text{BPR}} = 0.744 + 0.0077 = \mathbf{0.7517}$$

_(Jika setelah banyak iterasi skor item positif jauh melampaui item negatif sehingga $\sigma(\hat{x}_{uij}) \to 1$, maka nilai $-\ln(1) = \mathbf{0}$, yang menandakan kesalahan peringkat sudah hilang)._

### 4. Kelebihan & Kekurangan BPR

* **Kelebihan**:
   * **Mengoptimalkan Urutan Peringkat Secara Langsung:** Menggunakan pendekatan *pairwise* ($\hat{x}_{ui} > \hat{x}_{uj}$) untuk mempelajari urutan preferensi item, sehingga cocok untuk tugas rekomendasi *top-N ranking*.
   * **Hemat Memori & Cepat per Langkah:** Menggunakan *Stochastic Gradient Descent (SGD)* pada pasangan sampel sehingga tidak memerlukan perkalian matriks besar atau invers matriks seperti ALS.
   * **Cocok untuk Data Sangat Jarang (*Highly Sparse*):** Hanya berlatih pada pasangan interaksi yang ada dengan mengambil sampel acak dari item yang belum diklik (*negative sampling*), sehingga efektif pada katalog item berjumlah jutaan.
   * **Fleksibel untuk Berbagai Model:** Fungsi objektif BPR dapat diterapkan tidak hanya pada *Matrix Factorization*, tetapi juga pada arsitektur *deep learning* maupun *graph neural networks*.

* **Kekurangan**:
   * **Sensitif terhadap *Negative Sampling*:** Pemilihan item negatif ($j$) secara acak seragam terkadang mengambil sampel yang terlalu mudah ditebak sehingga proses belajar melambat di akhir pelatihan.
   * **Membutuhkan Penyetelan *Learning Rate* ($\eta$):** Berbeda dengan ALS yang bebas *learning rate*, konvergensi BPR sangat bergantung pada ketepatan nilai $\eta$ dan jumlah *epoch*.
   * **Mengabaikan Intensitas Interaksi:** BPR standar hanya membedakan item yang pernah diklik ($1$) dan belum diklik ($0$), tanpa membedakan apakah pengguna mengklik item tersebut sebanyak $1$ kali atau $50$ kali.
   * **Masalah *Cold-Start*:** Sama seperti metode *collaborative filtering* lainnya, BPR tidak dapat memprediksi peringkat bagi pengguna atau item baru yang belum memiliki riwayat interaksi sama sekali.
