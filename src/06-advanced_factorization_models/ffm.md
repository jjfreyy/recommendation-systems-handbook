## Field-aware Factorization Machines (FFM) dengan Stochastic Gradient Descent (SGD)

**Field-aware Factorization Machines (FFM)** adalah pengembangan lanjutan dari *Factorization Machines* (FM) yang dirancang khusus untuk data dengan fitur kategorikal multi-kelompok (*multi-field*). Alih-alih menggunakan satu vektor laten tunggal untuk setiap fitur, FFM mengelompokkan fitur ke dalam kategori induk bernama **Field** (misalnya: *User*, *Movie*, *Device*). Dengan pendekatan ini, sebuah fitur memiliki vektor laten yang berbeda-beda tergantung pada *field* dari fitur lawannya.

---

## 1. Persamaan Model & Pemetaan Variabel Kode

Model FFM memprediksi nilai target $\hat{y}(\mathbf{x})$ menggunakan persamaan berikut:

$$\hat{y}(\mathbf{x}) = \underbrace{w_0 + \sum_{i=1}^{n} w_i x_i}_{\text{Bagian Linear}} + \underbrace{\sum_{i=1}^{n} \sum_{j=i+1}^{n} \langle \mathbf{v}_{i, f_j}, \mathbf{v}_{j, f_i} \rangle x_i x_j}_{\text{Bagian Interaksi Spesifik Field}}$$

Berikut adalah pemetaan antara simbol matematis dengan atribut di dalam `class FieldAwareFactorizationMachine`:

| Simbol Matematis | Variabel dalam Kode | Penjelasan |
| :--- | :--- | :--- |
| $n$ | `self.numFeatures` | Jumlah total fitur pada vektor input $\mathbf{x}$. |
| $F$ | `self.numFields` | Jumlah total kategori induk (*field*) yang mengelompokkan fitur. |
| $f_i$ | `self.fieldMap` | Pemetaan indeks fitur ke-$i$ menuju indeks kategori induk (*field*)-nya. |
| $k$ | `self.latentDim` | Dimensi vektor laten (jumlah faktor tersembunyi untuk tiap interaksi *field*). |
| $\eta$ (*eta*) | `self.learningRate` | Laju pembelajaran yang mengatur besar langkah pembaruan bobot SGD. |
| $\lambda$ (*lambda*) | `self.regParam` | Parameter penalti regularisasi L2 untuk mencegah *overfitting*. |
| $w_0$ | `self.w0` | **Bias global** (skalar), nilai dasar prediksi saat semua fitur bernilai nol. |
| $\mathbf{w}$ ($w_i$) | `self.w` | **Vektor bobot linear** berukuran $(n,)$, mengukur pengaruh individu fitur ke-$i$. |
| $\mathbf{V}$ ($\mathbf{v}_{i, f_j}$) | `self.v` | **Tensor vektor laten 3D** berukuran $(n \times F \times k)$, merepresentasikan karakteristik fitur ke-$i$ saat berinteraksi dengan *field* $f_j$. |
| $\langle \mathbf{v}_{i, f_j}, \mathbf{v}_{j, f_i} \rangle$ | `np.dot(self.v[i, fieldJ], self.v[j, fieldI])` | Perkalian titik antar dua vektor laten spesifik *field* lawan. |

---

## 2. Cara Kerja Metode `predict(self, x, clip)`

Karena setiap pasangan fitur $(i, j)$ menggunakan vektor laten yang bergantung pada *field* lawannya ($f_j$ dan $f_i$), FFM tidak dapat disederhanakan menjadi $\mathcal{O}(kn)$ seperti FM standar. Komputasi dilakukan dengan mengiterasi pasangan fitur yang aktif saja ($x_i > 0$) dengan kompleksitas $\mathcal{O}(k m^2)$, di mana $m$ adalah jumlah fitur aktif (*non-zero*):

$$\text{interactionPart} = \sum_{i \in \text{aktif}} \sum_{\substack{j \in \text{aktif} \\ j > i}} \langle \mathbf{v}_{i, f_j}, \mathbf{v}_{j, f_i} \rangle x_i x_j$$

Alur komputasi di dalam `predict(x)`:
1. **`linearPart`:** Menghitung $w_0 + \mathbf{w} \cdot \mathbf{x}$ menggunakan `self.w0 + np.dot(self.w, x)`.
2. **`activeIndices`:** Mengambil indeks kolom yang bernilai tidak nol (`np.where(x > 0)[0]`) agar komputasi data *sparse* tetap cepat.
3. **Nested Loop Pasangan Aktif (`idxA`, `idxB`):** Memasangkan setiap dua fitur aktif $(i, j)$ dengan syarat $j > i$ agar tidak ada pasangan yang dihitung dua kali.
4. **`fieldI` & `fieldJ`:** Mencari kategori induk masing-masing fitur menggunakan `self.fieldMap[i]` dan `self.fieldMap[j]`.
5. **`dotProduct`:** Mengambil vektor fitur $i$ untuk *field* $j$ (`self.v[i, fieldJ]`) dan vektor fitur $j$ untuk *field* $i$ (`self.v[j, fieldI]`), lalu menghitung perkalian titiknya menggunakan `np.dot(...)`.
6. **`interactionPart`:** Mengalikan hasil `dotProduct` dengan nilai fitur $x_i$ dan $x_j$, lalu menjumlahkannya ke total interaksi.
7. **`np.clip`:** Saat evaluasi atau inference membatasi hasil prediksi mentah (`rawPred`) agar selalu berada dalam rentang skala rating yang valid (`1.0` hingga `5.0`).

---

## 3. Proses Pelatihan di Metode `fit(self, xTrain, yTrain, epochs)`

Metode `fit` melatih parameter model agar selisih antara tebakan ($\hat{y}$) dan jawaban asli ($y$) semakin kecil menggunakan *Stochastic Gradient Descent* (SGD).

### Tujuan Pelatihan (Fungsi *Loss*)
Model meminimalkan fungsi *loss* ($\mathcal{L}$) yang menggabungkan kesalahan prediksi kuadrat dan penalti regularisasi L2 pada seluruh parameter:

$$\mathcal{L} = \underbrace{\frac{1}{2} \left(\hat{y}(\mathbf{x}) - y\right)^2}_{\text{1. Error Tebakan (MSE)}} + \underbrace{\frac{\lambda}{2} \left( w_0^2 + \|\mathbf{w}\|^2 + \|\mathbf{V}\|_F^2 \right)}_{\text{2. Hukuman Regularisasi L2}}$$

* **Error Tebakan (MSE):** Mengukur seberapa jauh prediksi model ($\hat{y}$) meleset dari label sebenarnya ($y$).
* **Regularisasi L2 ($\lambda$):** Menahan nilai bobot dan tensor $\mathbf{V}$ agar tidak tumbuh terlalu besar, karena FFM memiliki jumlah parameter jauh lebih banyak dibanding FM.

---

### Langkah Pembaruan Parameter (Per Satu Baris Data)
Setiap kali membaca satu baris sampel `x` dan target `y`, model menjalankan 6 langkah pembaruan berikut:

1. **Hitung Selisih Tebakan (`error`):**
   $$e = \hat{y}(\mathbf{x}) - y$$
   Menghitung selisih tebakan model saat ini dengan nilai asli. Nilai positif berarti tebakan terlalu tinggi; negatif berarti terlalu rendah.

2. **Koreksi Nilai Dasar (`self.w0`):**
   $$w_0 \leftarrow w_0 - \eta \cdot (e + \lambda w_0)$$
   Memperbarui bias global ($w_0$) berlawanan arah dengan gradien *error* ditambah penalti regularisasi.

3. **Cari Fitur yang Aktif (`activeIndices`):**
   Mengambil indeks fitur dengan $x_i \neq 0$ menggunakan `np.where(x != 0)`. Fitur bernilai $0$ dilewati untuk menghemat waktu komputasi.

4. **Koreksi Bobot Fitur Tunggal (`self.w[i]`):**
   $$w_i \leftarrow w_i - \eta \cdot (e \cdot x_i + \lambda w_i)$$
   Menyesuaikan bobot linear ($w_i$) untuk setiap fitur aktif sesuai kontribusinya terhadap *error*.

5. **Akumulasi Gradien & Koreksi Tensor Vektor Laten (`self.v`):**
   $$\mathbf{v}_{i, f_j} \leftarrow \mathbf{v}_{i, f_j} - \eta \cdot (e \cdot x_i x_j \mathbf{v}_{j, f_i} + \lambda \mathbf{v}_{i, f_j})$$
   $$\mathbf{v}_{j, f_i} \leftarrow \mathbf{v}_{j, f_i} - \eta \cdot (e \cdot x_i x_j \mathbf{v}_{i, f_j} + \lambda \mathbf{v}_{j, f_i})$$
   * **Abaikan Field yang Sama:** Jika dua fitur berasal dari *field* yang sama (`fieldI == fieldJ`), pasangan tersebut dilewati karena FFM hanya menghitung interaksi antar-*field* yang berbeda.
   * **Penampung Gradien (`gradV`):** Seluruh gradien interaksi ($e \cdot x_i x_j \mathbf{v}$) dikumpulkan terlebih dahulu ke dalam matriks sementara `gradV` agar semua perhitungan memakai parameter lama yang sama.
   * **Pembaruan Serentak:** Setelah semua pasangan dihitung, penalti regularisasi ($\lambda \mathbf{V}$) ditambahkan ke `gradV`, lalu seluruh tensor `self.v` diperbarui sekaligus.

6. **Evaluasi Total Loss di Akhir Epoch (`lossHistory`):**
   Setelah seluruh baris data dalam satu *epoch* selesai diproses, model menghitung ulang prediksi terbaru untuk mencatat nilai total *objective loss* ($\mathcal{L} = \text{predLoss} + \text{regLoss}$).


---

## 4. Contoh Hitungan Sederhana

Misalkan kita memprediksi rating **User 1** untuk **Movie A** dengan $n = 2$ fitur aktif (`x = [1, 1]`), $F = 2$ *field* (`fieldMap = [0, 1]`, di mana `0` = *User* dan `1` = *Movie*), serta dimensi laten $k = 2$:
* **Parameter terlatih:**
  * Bias global: $w_0 = 3.0$
  * Bobot linear: $\mathbf{w} = [0.5, 0.4]$
  * Vektor laten spesifik *field*:
    * $\mathbf{v}_{\text{User 1}, \text{Movie}} = [0.8, 0.3]$ (vektor *User 1* saat berinteraksi dengan *field Movie*)
    * $\mathbf{v}_{\text{Movie A}, \text{User}} = [0.9, 0.4]$ (vektor *Movie A* saat berinteraksi dengan *field User*)

**Langkah Perhitungan:**

$$\hat{y}(\mathbf{x}) = \underbrace{w_0 + \sum_{i=1}^{n} w_i x_i}_{\text{Bagian Linear}} + \underbrace{\sum_{i=1}^{n} \sum_{j=i+1}^{n} \langle \mathbf{v}_{i, f_j}, \mathbf{v}_{j, f_i} \rangle x_i x_j}_{\text{Bagian Interaksi Spesifik Field}}$$

1. **`linearPart`:**
   $$3.0 + (0.5 \times 1) + (0.4 \times 1) = 3.9$$
2. **`interactionPart`:**
   * `dotProduct` ($\langle \mathbf{v}_{0, 1}, \mathbf{v}_{1, 0} \rangle$): $(0.8 \times 0.9) + (0.3 \times 0.4) = 0.72 + 0.12 = 0.84$
   * Hasil interaksi: $0.84 \times 1 \times 1 = 0.84$
3. **Prediksi Akhir (`np.clip`):**
   $$\text{rawPred} = 3.9 + 0.84 = 4.74 \rightarrow \text{clip}(4.74, 1.0, 5.0) = \mathbf{4.74}$$

---

## 5. Aplikasi Field-aware Factorization Machines (FFM)

Field-aware Factorization Machines (FFM) dapat digunakan pada berbagai sistem rekomendasi dan prediksi yang melibatkan interaksi antar-fitur dari kelompok berbeda (*multi-field*), terutama pada dataset dengan karakteristik *sparse*:

1. **Rekomendasi Film:** Memperkirakan rating pengguna terhadap film berdasarkan interaksi pengguna–film. Pada konfigurasi MovieLens ini, model memprediksi rating dalam rentang **1–5** menggunakan kombinasi bobot linear dan vektor laten yang spesifik terhadap *field*.
2. **Rekomendasi Produk E-Commerce:** Memprediksi preferensi pengguna terhadap produk berdasarkan interaksi antara pengguna, produk, kategori, dan atribut lainnya, dengan representasi laten yang berbeda untuk setiap pasangan *field*.
3. **Rekomendasi Konten Digital:** Memperkirakan ketertarikan pengguna terhadap musik, video, atau artikel dengan mempelajari interaksi antara pengguna, konten, dan fitur kontekstual dari berbagai *field*.
4. **Prediksi Klik Iklan (*Click-Through Rate*):** Memperkirakan kemungkinan pengguna mengklik iklan berdasarkan interaksi antara profil pengguna, karakteristik iklan, perangkat, dan konteks penayangan menggunakan vektor laten yang disesuaikan dengan *field* masing-masing.

---

## 6. Kelebihan dan Kekurangan Field-aware Factorization Machines

| Kelebihan (*Pros*) | Kekurangan (*Cons*) |
| :--- | :--- |
| **Akurasi Lebih Tinggi pada Data Multi-Field:** Memisahkan ruang laten antar kategori induk (misal interaksi *User–Movie* berbeda dengan *User–Device*), sehingga menangkap konteks jauh lebih tajam dibanding FM. | **Konsumsi Memori Jauh Lebih Besar:** Ukuran matriks parameter meningkat dari $\mathcal{O}(nk)$ pada FM menjadi $\mathcal{O}(nFk)$, sehingga membutuhkan RAM besar jika jumlah *field* ($F$) banyak. |
| **Standar Emas pada Prediksi CTR & Iklan:** Terbukti unggul dalam berbagai kompetisi sistem rekomendasi dan prediksi klik iklan (*Click-Through Rate*) berskala industri. | **Waktu Komputasi Lebih Lambat:** Tidak memiliki trik penyederhanaan linear $\mathcal{O}(kn)$ seperti FM; kompleksitasnya adalah $\mathcal{O}(k m^2)$ per baris data ($m$ = jumlah fitur aktif). |
| **Representasi Kontekstual yang Fleksibel:** Satu fitur dapat memiliki perilaku yang sangat berbeda ketika dipasangkan dengan *field* yang berbeda tanpa saling mengganggu bobot latennya. | **Sangat Rentan Overfitting:** Karena jumlah parameter meningkat $F$ kali lipat, model mudah menghafal *noise* jika regularisasi L2 ($\lambda$) dan *early stopping* tidak diatur dengan ketat. |
