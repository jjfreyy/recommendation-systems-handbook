## 1. Alternating Least Squares (ALS)

---

### Rumus Matematis & Aturan Pembaruan (Update Rules)

Metode **Alternating Least Squares (ALS)** dari Hu, Koren, dan Volinsky (2008) memecah data interaksi menjadi **Preferensi ($p_{ui}$)** dan **Tingkat Keyakinan ($c_{ui}$)**.

**A. Nilai Preferensi ($p_{ui}$) & Keyakinan ($c_{ui}$)**

$$
p_{ui} = \begin{cases} 1 & \text{jika } r_{ui} > 0 \\ 0 & \text{jika } r_{ui} = 0 \end{cases}, \qquad c_{ui} = 1 + \alpha r_{ui}
$$

**B. Fungsi Objektif (Loss Function)**

$$
\mathcal{L} = \min_{x_*, y_*} \sum_{u,i} c_{ui} \left(p_{ui} - x_u^T y_i\right)^2 + \lambda \left( \sum_u \|x_u\|^2 + \sum_i \|y_i\|^2 \right)
$$

**C. Rumus Pembaruan Vektor (Closed-Form Solution)**
Untuk mencari nilai optimal $x_u$ dan $y_i$ secara bergantian:

- **Langkah 1 (Perbarui User $u$):**
  $$
  x_u = \left( Y^T Y + Y^T (C^u - I) Y + \lambda I \right)^{-1} Y^T C^u p(u)
  $$
- **Langkah 2 (Perbarui Item $i$):**
  $$
  y_i = \left( X^T X + X^T (C^i - I) X + \lambda I \right)^{-1} X^T C^i p(i)
  $$

---

### 2. Penjelasan Lengkap Setiap Simbol

**Indeks & Ukuran Dimensi:**

- **$u$**: Indeks untuk pengguna ke-$u$ (misalnya $u = 0, 1, 2, 3$).
- **$i$**: Indeks untuk item/film ke-$i$ (misalnya $i = 0, 1, 2, 3, 4$).
- **$k$**: Jumlah fitur tersembunyi (_latent factors_), misalnya $k = 3$ dimensi selera.

**Data & Bobot Interaksi:**

- **$R$ ($r_{ui}$)**: Matriks interaksi asli, di mana $r_{ui}$ adalah jumlah klik atau tontonan pengguna $u$ pada item $i$.
- **$P$ ($p_{ui}$)**: Matriks preferensi biner. $p_{ui} = 1$ artinya pengguna $u$ pernah berinteraksi dengan item $i$, sedangkan $p_{ui} = 0$ artinya belum pernah.
- **$p(u)$**: Vektor kolom berisi seluruh nilai preferensi milik pengguna $u$ terhadap semua item.
- **$p(i)$**: Vektor kolom berisi seluruh nilai preferensi dari semua pengguna terhadap item $i$.
- **$C$ ($c_{ui}$)**: Matriks keyakinan (_confidence_), di mana $c_{ui}$ mengukur seberapa yakin sistem bahwa pengguna $u$ menyukai item $i$.
- **$C^u$**: Matriks diagonal berukuran $(n \times n)$ yang berisi nilai keyakinan $c_{ui}$ khusus untuk pengguna $u$ pada semua item.
- **$C^i$**: Matriks diagonal berukuran $(m \times m)$ yang berisi nilai keyakinan $c_{ui}$ khusus untuk item $i$ dari semua pengguna.

**Parameter Model (Hyperparameters):**

- **$\alpha$ (Alpha)**: Konstanta pengali untuk mengatur seberapa besar kenaikan jumlah klik ($r_{ui}$) meningkatkan bobot keyakinan ($c_{ui}$).
- **$\lambda$ (Lambda)**: Konstanta regularisasi untuk menghukum angka vektor yang terlalu besar agar model tidak _overfitting_ (terlalu menghafal data).

**Matriks Fitur Tersembunyi & Operasi Aljabar:**

- **$X$ ($x_u$)**: Matriks fitur pengguna berukuran $(m \times k)$, di mana $x_u$ adalah vektor selera milik pengguna $u$.
- **$Y$ ($y_i$)**: Matriks fitur item berukuran $(n \times k)$, di mana $y_i$ adalah vektor karakteristik milik item $i$.
- **$\hat{p}_{ui} = x_u^T y_i$**: Skor prediksi preferensi pengguna $u$ terhadap item $i$ hasil perkalian titik (_dot product_) vektor $x_u$ dan $y_i$.
- **$I$**: Matriks identitas (bernilai $1$ pada diagonal utama, dan $0$ di posisi lainnya).
- **$^T$ (Transpose)**: Operasi membalik baris matriks menjadi kolom (contoh: $Y^T$ adalah transpose dari $Y$).
- **$^{-1}$ (Inverse)**: Operasi invers matriks untuk menyelesaikan persamaan linear $A x_u = b$ menjadi $x_u = A^{-1} b$.
- **$\|x_u\|^2$**: Kuadrat panjang vektor (_L2 norm_), yaitu penjumlahan kuadrat dari seluruh elemen di dalam vektor $x_u$.
- **$\mathcal{L}$**: Nilai total _Loss_ (kesalahan prediksi ditambah penalti regularisasi) yang ingin diminimalkan.

---

### 3. Contoh Perhitungan Manual (Langkah demi Langkah)

Misalkan kita memiliki **1 Pengguna ($u=0$)** dan **2 Film ($i=0$ Sci-Fi, $i=1$ Horor)** dengan parameter **$\alpha = 40$**, **$\lambda = 0.1$**, dan **$k = 1$ fitur tersembunyi**.

Data interaksi asli pengguna:

- Film 0 (Sci-Fi) ditonton **$r_{0,0} = 5$ kali**.
- Film 1 (Horor) belum pernah ditonton (**$r_{0,1} = 0$**).

---

#### **Tahap 1: Menghitung Preferensi ($p_{ui}$) dan Keyakinan ($c_{ui}$)**

Berdasarkan rumus $p_{ui}$ dan $c_{ui} = 1 + \alpha r_{ui}$:

1. **Film 0 (Sci-Fi):** Karena $r_{0,0} = 5 > 0$, maka **$p_{0,0} = 1$** dan **$c_{0,0} = 1 + (40 \times 5) = 201$**.
2. **Film 1 (Horor):** Karena $r_{0,1} = 0$, maka **$p_{0,1} = 0$** dan **$c_{0,1} = 1 + (40 \times 0) = 1$**.

Didapat vektor preferensi $p(0) = \begin{bmatrix} 1 \\ 0 \end{bmatrix}$ dan matriks diagonal keyakinan untuk User 0:

$$
C^0 = \begin{bmatrix} 201 & 0 \\ 0 & 1 \end{bmatrix}
$$

---

#### **Tahap 2: Langkah 1 — Menghitung Pembaruan Vektor User ($x_0$)**

Misalkan matriks karakteristik item awal adalah $Y = \begin{bmatrix} 0.5 \\ 0.2 \end{bmatrix}$. Kita mengunci $Y$ lalu menghitung nilai baru $x_0$ menggunakan rumus:

$$
x_0 = \left( Y^T Y + Y^T (C^0 - I) Y + \lambda I \right)^{-1} Y^T C^0 p(0)
$$

1. **Hitung $Y^T Y$:**

   $$
   Y^T Y = \begin{bmatrix} 0.5 & 0.2 \end{bmatrix} \begin{bmatrix} 0.5 \\ 0.2 \end{bmatrix} = (0.5)^2 + (0.2)^2 = \mathbf{0.29}
   $$
2. **Hitung Trik Komputasi $Y^T (C^0 - I) Y$:**
   Kurangi diagonal $C^0$ dengan identitas $I$ untuk menyisakan bobot ekstra saja (Film 1 menjadi $0$):

   $$
   C^0 - I = \begin{bmatrix} 201-1 & 0 \\ 0 & 1-1 \end{bmatrix} = \begin{bmatrix} 200 & 0 \\ 0 & 0 \end{bmatrix}
   $$

   Kalikan dari kiri ke kanan:

   $$
   Y^T (C^0 - I) Y = \begin{bmatrix} 0.5 & 0.2 \end{bmatrix} \begin{bmatrix} 200 & 0 \\ 0 & 0 \end{bmatrix} \begin{bmatrix} 0.5 \\ 0.2 \end{bmatrix} = \begin{bmatrix} 100 & 0 \end{bmatrix} \begin{bmatrix} 0.5 \\ 0.2 \end{bmatrix} = \mathbf{50}
   $$
3. **Susun Matriks $A$ (Sisi Kiri):**

   $$
   A = Y^T Y + Y^T (C^0 - I) Y + \lambda I = 0.29 + 50 + 0.1 = \mathbf{50.39}
   $$
4. **Susun Vektor Target $b$ (Sisi Kanan):**

   $$
   b = Y^T C^0 p(0) = \begin{bmatrix} 0.5 & 0.2 \end{bmatrix} \begin{bmatrix} 201 & 0 \\ 0 & 1 \end{bmatrix} \begin{bmatrix} 1 \\ 0 \end{bmatrix} = (0.5 \times 201 \times 1) + (0.2 \times 1 \times 0) = \mathbf{100.5}
   $$
5. **Dapatkan Nilai $x_0$ Baru ($x_0 = A^{-1} b$):**

   $$
   x_0 = \frac{100.5}{50.39} \approx \mathbf{1.994}
   $$

---

#### **Tahap 3: Langkah 2 — Menghitung Pembaruan Vektor Item ($y_0$ dan $y_1$)**

Sekarang kita **mengunci matriks User $X = \begin{bmatrix} 1.994 \end{bmatrix}$** yang baru didapat, lalu memperbarui karakteristik masing-masing film menggunakan rumus:

$$
y_i = \left( X^T X + X^T (C^i - I) X + \lambda I \right)^{-1} X^T C^i p(i)
$$

- **Hitung $X^T X$ (berlaku untuk semua item):**
  $$
  X^T X = (1.994)^2 \approx \mathbf{3.976}
  $$

**A. Pembaruan untuk Film 0 (Sci-Fi, $i=0$):**
Diketahui $C^0 = \begin{bmatrix} 201 \end{bmatrix}$ dan $p(0) = \begin{bmatrix} 1 \end{bmatrix}$:

1. **Hitung $X^T (C^0 - I) X$:**

   $$
   C^0 - I = 201 - 1 = 200 \implies X^T (C^0 - I) X = 1.994 \times 200 \times 1.994 \approx \mathbf{795.207}
   $$
2. **Susun $A$ dan $b$:**

   $$
   A = 3.976 + 795.207 + 0.1 = \mathbf{799.283}
   $$

   $$
   b = X^T C^0 p(0) = 1.994 \times 201 \times 1 = \mathbf{400.794}
   $$
3. **Dapatkan Nilai $y_0$ Baru:**

   $$
   y_0 = \frac{400.794}{799.283} \approx \mathbf{0.501}
   $$

**B. Pembaruan untuk Film 1 (Horor, $i=1$):**
Diketahui $C^1 = \begin{bmatrix} 1 \end{bmatrix}$ dan $p(1) = \begin{bmatrix} 0 \end{bmatrix}$:

1. **Hitung $X^T (C^1 - I) X$:**

   $$
   C^1 - I = 1 - 1 = 0 \implies X^T (C^1 - I) X = 1.994 \times 0 \times 1.994 = \mathbf{0}
   $$
2. **Susun $A$ dan $b$:**

   $$
   A = 3.976 + 0 + 0.1 = \mathbf{4.076}
   $$

   $$
   b = X^T C^1 p(1) = 1.994 \times 1 \times 0 = \mathbf{0}
   $$
3. **Dapatkan Nilai $y_1$ Baru:**

   $$
   y_1 = \frac{0}{4.076} = \mathbf{0}
   $$

_(Hasil pembaruan matriks item setelah 1 iterasi penuh: $Y = \begin{bmatrix} 0.501 \\ 0 \end{bmatrix}$)_

---

#### **Tahap 4: Cek Skor Prediksi ($\hat{p}_{0,i}$) & Evaluasi Loss ($\mathcal{L}$)**

Kalikan $X$ dan $Y^T$ terbaru untuk melihat hasil belajar model pada iterasi pertama:

- **Prediksi Film 0 (Sci-Fi):** $\hat{p}_{0,0} = x_0 \times y_0 = 1.994 \times 0.501 \approx \mathbf{0.999}$ (mendekati target $1$).
- **Prediksi Film 1 (Horor):** $\hat{p}_{0,1} = x_0 \times y_1 = 1.994 \times 0 = \mathbf{0.000}$ (tepat di target $0$).

Hitung nilai total error (**Loss $\mathcal{L}$**):

$$
\mathcal{L} = \underbrace{201(1 - 0.999)^2 + 1(0 - 0)^2}_{\text{Error Terbobot}} + \underbrace{0.1 \left( 1.994^2 + 0.501^2 + 0^2 \right)}_{\text{Penalti Regularisasi}} \approx 0.0002 + 0.4227 = \mathbf{0.4229}
$$

### 4. Kelebihan & Kekurangan ALS

#### Kelebihan (Pros)

- **Bekerja pada Data Perilaku Alami:** Memanfaatkan sinyal implisit seperti klik, riwayat tontonan, atau jumlah pembelian tanpa membebani pengguna untuk memberikan rating bintang.
- **Optimasi Stabil Tanpa Learning Rate:** Menggunakan penyelesaian *closed-form* pada setiap pembaruan vektor pengguna dan item, sehingga tidak memerlukan pengaturan *learning rate* dan dapat menurunkan nilai *loss* secara bertahap.
- **Memperhitungkan Interaksi yang Tidak Teramati:** Menggunakan trik komputasi $Y^T Y + Y^T(C^u - I)Y$ untuk memperhitungkan seluruh pasangan pengguna-item, termasuk yang belum memiliki interaksi, dengan bobot keyakinan rendah secara efisien.
- **Mudah Diparalelkan (*Scalable*):** Pembaruan vektor setiap pengguna ($x_u$) dan item ($y_i$) dapat dilakukan secara paralel dalam masing-masing tahap pembaruan ALS, sehingga cocok untuk dataset berskala besar.

#### Kekurangan (Cons)

- **Pendekatan *Pointwise*:** Model mengoptimalkan kesalahan prediksi preferensi setiap pasangan pengguna-item, bukan secara langsung mengoptimalkan urutan rekomendasi (*top-N ranking*) seperti pendekatan *pairwise* (misalnya BPR).
- **Beban Komputasi Sistem Persamaan Linear:** Membutuhkan penyelesaian sistem persamaan linear berukuran $(k \times k)$ untuk setiap pengguna dan item pada tiap iterasi, sehingga biaya komputasi meningkat ketika jumlah faktor laten ($k$) semakin besar.
- **Sensitif terhadap Bobot Keyakinan ($\alpha$):** Kualitas rekomendasi sangat bergantung pada ketepatan pengaturan parameter $\alpha$ dalam membedakan item yang sering diklik dengan item yang belum pernah disentuh.
- **Masalah *Cold-Start*:** Tidak dapat memberikan rekomendasi yang dipersonalisasi bagi pengguna baru atau item baru yang belum memiliki riwayat interaksi sama sekali.
