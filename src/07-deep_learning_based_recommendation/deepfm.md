## Deep Factorization Machine (DeepFM)

**Deep Factorization Machine (DeepFM)** adalah model rekomendasi yang menggabungkan **Factorization Machine (FM)** dan **Deep Neural Network (DNN)**. FM mempelajari kontribusi setiap fitur dan interaksi antar pasangan fitur melalui perkalian titik (*dot product*). DNN mempelajari hubungan nonlinier dari embedding yang sama. Untuk pasangan pengguna–film, kedua komponen menghasilkan skor yang dijumlahkan menjadi satu **logit**.

Pada implementasi `class DeepFM(nn.Module)`, fungsi `encodeDeepFM()` mengubah ID pengguna dan film menjadi **vektor fitur**. Metode `forward()` menerima vektor tersebut dan menghasilkan logit. Fungsi `trainDeepFM()` menggunakan `nn.BCEWithLogitsLoss()` selama pelatihan. Saat inferensi, `torch.sigmoid(logits)` mengubah logit menjadi probabilitas bahwa pengguna memberi rating positif.

> **Catatan:** Penggunaan **GPU direkomendasikan** untuk mempercepat proses pelatihan DeepFM, khususnya ketika jumlah data, dimensi embedding, atau jumlah eksperimen meningkat. Pelatihan tetap dapat dilakukan menggunakan **CPU**, tetapi biasanya membutuhkan waktu lebih lama. Jika komputer tidak memiliki GPU yang kompatibel, alternatifnya adalah menjalankan notebook melalui **Google Colab** atau **Kaggle Notebooks** dengan akselerator GPU, sesuai ketersediaan dan batas penggunaan masing-masing layanan.

---

## 1. Persamaan Model & Pemetaan Variabel Kode

Model DeepFM menggabungkan hasil FM dan DNN menggunakan persamaan berikut.

$$
\begin{aligned}
\mathbf e_j &= x_j\mathbf v_j \\
y_{\mathrm{FM}} &= w_0+\sum_{j=0}^{n-1} [\mathbf w]_j x_j
  +\sum_{0\le j<t<n}\langle\mathbf e_j,\mathbf e_t\rangle \\
\mathbf a^{(0)} &= \operatorname{concat}(\mathbf e_0,\ldots,\mathbf e_{n-1}) \\
\mathbf a^{(\ell)} &= \operatorname{ReLU}\!\left(\mathbf W^{(\ell)}\mathbf a^{(\ell-1)}+\mathbf b^{(\ell)}\right) \\
y_{\mathrm{DNN}} &= \mathbf h^\top\mathbf a^{(L)}+c \\
z_{ui} &= y_{\mathrm{FM}}+y_{\mathrm{DNN}} \\
\hat y_{ui} &= \sigma(z_{ui})=\frac{1}{1+e^{-z_{ui}}}.
\end{aligned}
$$

Indeks kolom fitur dimulai dari 0 agar sesuai dengan pengindeksan PyTorch. Setiap persamaan di atas berlaku untuk satu sampel. Kode menghitung seluruh sampel dalam satu *batch* sekaligus.

### Notasi Umum: Pengguna, Item, dan Embedding

Untuk pengguna $u$ dan film $i$, `encodeDeepFM()` menempatkan fitur pengguna pada kolom $u$ dan fitur film pada kolom $U+i$.

$$
n=U+I,\qquad
x_j=
\begin{cases}
1, & j=u \text{ atau } j=U+i,\\
0, & \text{lainnya}.
\end{cases}
$$

| Simbol Matematis            | Variabel dalam Kode                             | Penjelasan                                                                                                                            |
| :-------------------------- | :---------------------------------------------- | :------------------------------------------------------------------------------------------------------------------------------------ |
| $u,\ i$                   | `userIds`, `itemIds`                        | Indeks pengguna dan film setelah pengodean. Keduanya dimulai dari 0.                                                                  |
| $U,\ I$                   | `numUsers`, `numItems`                      | Jumlah pengguna dan film unik pada data yang telah diproses.                                                                          |
| $n$                       | `self.numFeatures`                            | Jumlah kolom input. Model diinisialisasi dengan `numFeatures=numUsers + numItems`.                                                  |
| $B$                       | `batchSize`, `x.size(0)`                    | Jumlah sampel dalam satu batch.                                                                                                       |
| $j,\ x_j$                 | Indeks kolom, `x[:, j]`                       | Posisi fitur dan nilainya pada setiap sampel.                                                                                         |
| $k$                       | `self.embedDim`                               | Jumlah koordinat laten untuk setiap fitur.                                                                                            |
| $\mathbf V,\ \mathbf v_j$ | `self.embed.weight`, `self.embed.weight[j]` | Matriks embedding berukuran $(n,k)$ dan vektor embedding pada baris $j$.                                                          |
| $\mathbf e_j$             | `e[:, j, :]`                                  | Embedding berbobot $x_j\mathbf v_j$. Fitur aktif menyumbangkan $\mathbf v_j$, sedangkan fitur bernilai 0 menghasilkan vektor nol. |

Misalnya, dengan 3 pengguna dan 2 film, pasangan `userId=1` dan `itemId=0` mengaktifkan kolom 1 dan $3+0=3$. Vektor inputnya adalah $[0,1,0,1,0]$. Film dengan ID 0 tetap memiliki fitur bernilai 1 pada kolomnya.

### Notasi Factorization Machine (FM)

FM menjumlahkan bias global, kontribusi linear, dan interaksi pasangan fitur. Untuk koordinat laten $f$, kode menghitung kuadrat jumlah dan jumlah kuadrat secara terpisah.

$$
\begin{aligned}
S_f &= \left(\sum_{j=0}^{n-1} e_{jf}\right)^2,
& Q_f &= \sum_{j=0}^{n-1} e_{jf}^2,\\
y_{\mathrm{FM}} &=
\underbrace{w_0+\sum_{j=0}^{n-1}[\mathbf w]_j x_j}_{\text{bagian linear}}
+\underbrace{\frac12\sum_{f=1}^{k}(S_f-Q_f)}_{\text{bagian interaksi}}.
\end{aligned}
$$

| Simbol Matematis                 | Variabel dalam Kode | Penjelasan                                                                                                    |
| :------------------------------- | :------------------ | :------------------------------------------------------------------------------------------------------------ |
| $w_0$                          | `self.w0`         | Bias global yang diinisialisasi dengan 0.                                                                     |
| $[\mathbf w]_j$                | `self.w[j]`       | Bobot linear fitur ke-$j$ yang diinisialisasi dengan 0.                                                     |
| $w_0+\sum_j [\mathbf w]_j x_j$ | `linearPart`      | Pada satu pasangan pengguna–film, nilainya adalah $w_0+[\mathbf w]_u+[\mathbf w]_{U+i}$.                   |
| $e_{jf}$                       | Satu elemen `e`   | Koordinat laten ke-$f$ dari embedding berbobot fitur ke-$j$.                                              |
| $S_f$                          | `sumSquare`       | Menjumlahkan embedding pada dimensi fitur, lalu mengkuadratkan hasilnya.                                      |
| $Q_f$                          | `squareSum`       | Mengkuadratkan setiap elemen embedding, lalu menjumlahkannya pada dimensi fitur.                              |
| $\frac12\sum_f(S_f-Q_f)$       | `interactionPart` | Total interaksi pasangan fitur. Faktor $\frac12$ mengoreksi penghitungan setiap pasangan sebanyak dua kali. |
| $y_{\mathrm{FM}}$              | `fm`              | Skor FM yang diperoleh dari `linearPart + interactionPart`.                                                 |

Saat hanya pengguna dan film yang aktif, interaksinya sama dengan $\langle\mathbf v_u,\mathbf v_{U+i}\rangle$. Kode menghitungnya melalui `sumSquare` dan `squareSum` sehingga persamaan yang sama juga berlaku untuk lebih banyak fitur aktif.

### Notasi Deep Neural Network (DNN)

DNN menggabungkan seluruh embedding berbobot sesuai urutan kolom fitur, kemudian memproses vektor gabungan melalui hidden layer.

$$
\mathbf a^{(0)}=\operatorname{concat}(\mathbf e_0,\ldots,\mathbf e_{n-1}),\qquad
\mathbf a^{(\ell)}=\operatorname{ReLU}\!\left(\mathbf W^{(\ell)}\mathbf a^{(\ell-1)}+\mathbf b^{(\ell)}\right).
$$

| Simbol Matematis                            | Variabel dalam Kode                          | Penjelasan                                                                                     |
| :------------------------------------------ | :------------------------------------------- | :--------------------------------------------------------------------------------------------- |
| $\mathbf a^{(0)}$                         | `a0 = e.flatten(start_dim=1)`              | Vektor input DNN berukuran $n k$ per sampel. Posisi fitur yang tidak aktif tetap terisi nol. |
| $\ell,\ L$                                | Posisi hidden layer, `len(hiddenUnits)`    | Nomor hidden layer dan jumlah seluruh hidden layer.                                            |
| $\mathbf W^{(\ell)},\ \mathbf b^{(\ell)}$ | `nn.Linear(inFeatures, unit)`              | Matriks bobot dan vektor bias pada hidden layer ke-$\ell$.                                   |
| $\operatorname{ReLU}$                     | `nn.ReLU()`                                | Fungsi aktivasi $\max(0,t)$ untuk setiap elemen $t$.                                       |
| $\mathbf a^{(L)}$                         | `dnnInput = self.dnn(a0)`                  | Hasil hidden layer terakhir yang menjadi input bagi layer output.                              |
| $\mathbf h,\ c$                           | `self.output.weight`, `self.output.bias` | Bobot dan bias yang mengubah representasi akhir menjadi satu skor.                             |
| $y_{\mathrm{DNN}}$                        | `dnnOutput`                                | Skor DNN yang dihitung dengan `self.output(dnnInput).squeeze(-1)`.                           |

### Notasi Deep Factorization Machine (DeepFM)

$$
z_{ui}=y_{\mathrm{FM}}+y_{\mathrm{DNN}},\qquad \hat y_{ui}=\sigma(z_{ui}).
$$

| Simbol Matematis | Variabel dalam Kode               | Penjelasan                                                                                   |
| :--------------- | :-------------------------------- | :------------------------------------------------------------------------------------------- |
| $z_{ui}$       | `logits = fm + dnnOutput`       | Skor mentah yang dikembalikan oleh `forward()` untuk setiap pasangan pengguna–film.       |
| $\sigma$       | `torch.sigmoid(logits)`         | Fungsi yang mengubah logit menjadi probabilitas saat inferensi.                              |
| $\hat y_{ui}$  | `probabilities` (saat evaluasi) | Probabilitas prediksi untuk target positif, yaitu rating 4–5 pada data yang telah disaring. |

Dengan `embedDim=16` dan `hiddenUnits=(32, 16, 8)`, DNN menerima **$16n$ fitur** per sampel dan menghasilkan **8 fitur** pada hidden layer terakhir. Layer output mengubah 8 fitur tersebut menjadi **1 skor DNN** yang dijumlahkan dengan **1 skor FM**.

---

## 2. Cara Kerja Metode `forward(self, x)`

Sebelum `forward()` dipanggil, `encodeDeepFM()` membuat tensor `float32` berukuran `(batchSize, numUsers + numItems)` pada perangkat yang sama dengan `userIds`. Tensor `rows` memasangkan setiap baris dengan ID pengguna dan film milik sampel tersebut.

Alur komputasi di dalam `forward(x)` mengikuti urutan berikut.

1. **`e`** mengambil seluruh baris `self.embed` dan mengalikannya dengan `x.unsqueeze(-1)`. Hasilnya berukuran `(batchSize, numFeatures, embedDim)` dan digunakan bersama oleh FM dan DNN.
2. **`linearPart`** menghitung `self.w0 + (self.w * x).sum(dim=1)` sehingga setiap sampel memperoleh satu skor linear.
3. **`sumSquare` dan `squareSum`** menghitung dua tensor berukuran `(batchSize, embedDim)`. Operasi `dim=1` pada `e` menjumlahkan fitur dalam satu sampel.
4. **`interactionPart` dan `fm`** menjumlahkan selisih kedua tensor pada dimensi laten, mengalikannya dengan 0.5, lalu menambahkan hasil interaksi ke skor linear.
5. **`a0`** meratakan dimensi fitur dan embedding melalui `e.flatten(start_dim=1)`. Dimensi batch tetap terpisah.
6. **`dnnInput` dan `dnnOutput`** memproses `a0` melalui `self.dnn` dan `self.output`. Operasi `squeeze(-1)` mengubah bentuk `(batchSize, 1)` menjadi `(batchSize,)`.
7. **`logits`** menjumlahkan `fm` dan `dnnOutput` untuk menghasilkan satu logit per sampel.

Konfigurasi `hiddenUnits=(32, 16, 8)` menghasilkan urutan dimensi $nk\rightarrow32\rightarrow16\rightarrow8$ sebelum layer output. Meskipun hanya dua fitur yang aktif, `flatten(start_dim=1)` mempertahankan posisi seluruh $n$ fitur pada input DNN.

---

## 3. Proses Pelatihan dengan Adam, Binary Cross-Entropy, dan Early Stopping

Fungsi `trainDeepFM(model)` melatih model dengan **Adam**, learning rate awal `lr=1e-3`, dan maksimum `epochs=20`. FM dan DNN menggunakan tabel embedding yang sama sehingga gradien dari kedua komponen berkontribusi pada pembaruan `self.embed.weight`.

### Tujuan Pelatihan (Fungsi *Loss*)

Untuk pasangan pengguna–film dengan logit $z_{ui}$ dan target biner $y_{ui}$, loss satu sampel adalah

$$
\ell(z_{ui},y_{ui})
=-\big[y_{ui}\log\sigma(z_{ui})+(1-y_{ui})\log(1-\sigma(z_{ui}))\big].
$$

Untuk satu *batch* $\mathcal B$ berisi $B$ sampel, `criterion(logits, y)` menghasilkan rata-rata berikut.

$$
\mathcal L_{\mathrm{BCE}}=\frac{1}{B}\sum_{(u,i)\in\mathcal B}\ell(z_{ui},y_{ui}).
$$

* **Target Positif ($y_{ui}=1$)** diberikan pada rating 4–5.
* **Target Negatif ($y_{ui}=0$)** diberikan pada rating 1–2. Rating 3 dikeluarkan saat pemrosesan data.
* **`BCEWithLogitsLoss`** menghitung sigmoid dan BCE secara numerik stabil langsung dari logit. Nilai `loss` inilah yang digunakan oleh `loss.backward()`.

### Langkah Pembaruan Parameter (Per Satu Batch)

1. **`model.train()`** mengaktifkan mode pelatihan pada awal setiap epoch.
2. **`userBatch`, `itemBatch`, dan `y`** dipindahkan ke `device`. Fungsi `encodeDeepFM(userBatch, itemBatch, numUsers, numItems)` membentuk input `x`.
3. **`optimizer.zero_grad()`** mengosongkan gradien sebelum menghitung gradien untuk batch saat ini.
4. **`logits` dan `loss`** dihitung melalui `model(x)` dan `criterion(logits, y)`.
5. **`loss.backward()`** menghitung gradien terhadap embedding, bobot linear FM, bias, dan parameter DNN.
6. **`optimizer.step()`** memperbarui parameter model menggunakan Adam.
7. **`trainLoss`** mengakumulasi `loss.item() * x.size(0)`. Setelah seluruh batch selesai, hasilnya dibagi dengan `len(trainLoader.dataset)` dan disimpan dalam `trainLossHistory`. Dengan cara ini, batch terakhir yang lebih kecil mendapat bobot sesuai jumlah sampelnya.

### Validasi dan Early Stopping

Setelah setiap epoch, `model.eval()` dan `torch.no_grad()` digunakan untuk menghitung validation loss. Pasangan pengguna–film dikodekan dengan fungsi dan urutan argumen yang sama seperti saat pelatihan. Rata-rata loss seluruh sampel validasi disimpan dalam `valLossHistory`.

Jika `valLoss < bestValLoss`, fungsi menyimpan nomor epoch berbasis 1 pada `bestEpoch`, menyalin parameter dengan `deepcopy(model.state_dict())`, dan mengatur `patienceCounter` ke 0. Jika validation loss tetap atau meningkat, penghitung bertambah satu. Dengan `patience=3`, pelatihan berhenti setelah **3 epoch berturut-turut** tanpa perbaikan.

Di akhir pelatihan, `model.load_state_dict(bestModelState)` memulihkan parameter dari epoch terbaik. Fungsi mengembalikan kamus berisi `bestEpoch`, `bestValLoss`, `trainLossHistory`, dan `valLossHistory`.

---

## 4. Contoh Hitungan Sederhana

Misalkan model memprediksi apakah **User A** menyukai **Movie A**. Untuk mempermudah perhitungan, digunakan 1 pengguna, 1 film, `embedDim=2`, dan satu hidden layer dengan 1 neuron (`hiddenUnits=(1,)`). Kedua ID bernilai 0 dalam kelompoknya masing-masing. Parameter berikut dipilih untuk ilustrasi.

* **Parameter linear FM:** $w_0=0.1$ dan $\mathbf w=[0.2,-0.1]$. Simbol $w_0$ di sini adalah bias global `self.w0`. Kedua elemen $\mathbf w$ adalah bobot fitur dalam `self.w`.
* **Embedding pengguna dan film:** $\mathbf v_u=[0.2,0.4]$ dan $\mathbf v_{U+i}=[0.3,0.1]$.
* **Parameter hidden layer DNN:** $\mathbf W^{(1)}=[1,0,1,0]$ dan $b^{(1)}=0$.
* **Parameter output DNN:** $h=0.4$ dan $c=0.1$.

**Langkah Perhitungan:**

1. **`x` dan `e` (Input dan Embedding).** Dengan $U=1$, `encodeDeepFM()` mengaktifkan kolom pengguna 0 dan kolom film $1+0=1$. Kedua embedding dikalikan dengan 1.

   $$
   \mathbf x=[1,1],\qquad
   \mathbf E=\begin{bmatrix}0.2&0.4\\0.3&0.1\end{bmatrix}.
   $$
2. **`linearPart` (Bagian Linear FM).** Jumlahkan bias global dan kedua bobot fitur aktif.

   $$
   0.1+(0.2\times1)+(-0.1\times1)=0.2.
   $$
3. **`interactionPart` dan `fm` (Interaksi FM).** Perhitungan mengikuti urutan operasi pada `forward()`.

   $$
   \begin{aligned}
   \texttt{sumSquare} &= [(0.2+0.3)^2,\ (0.4+0.1)^2]=[0.25,0.25],\\
   \texttt{squareSum} &= [0.2^2+0.3^2,\ 0.4^2+0.1^2]=[0.13,0.17],\\
   \texttt{interactionPart} &= 0.5\big[(0.25-0.13)+(0.25-0.17)\big]=0.10,\\
   y_{\mathrm{FM}} &= 0.2+0.10=0.30.
   \end{aligned}
   $$
4. **`a0` dan `dnnInput` (Input dan Hidden Layer DNN).** Ratakan kedua embedding, lalu terapkan transformasi linear dan ReLU.

   $$
   \begin{aligned}
   \mathbf a^{(0)} &= [0.2,0.4,0.3,0.1],\\
   a^{(1)} &= \operatorname{ReLU}(1\times0.2+0\times0.4+1\times0.3+0\times0.1+0)=0.5.
   \end{aligned}
   $$
5. **`dnnOutput` dan `logits` (Skor Mentah).** Hitung skor DNN, lalu jumlahkan dengan skor FM.

   $$
   y_{\mathrm{DNN}}=0.4\times0.5+0.1=0.30,\qquad
   z_{ui}=0.30+0.30=0.60.
   $$
6. **`sigmoid` dan `loss` (Probabilitas dan BCE).** Untuk target $y_{ui}=1$, BCE bernilai negatif logaritma natural dari probabilitas prediksi.

   $$
   \hat y_{ui}=\frac{1}{1+e^{-0.60}}\approx\mathbf{0.6457},\qquad
   \ell(0.60,1)=-\log(\sigma(0.60))\approx\mathbf{0.4375}.
   $$

Dengan ambang klasifikasi **0.5**, probabilitas $0.6457$ menghasilkan label prediksi **1 (positif)**. Nilai tersebut berasal dari parameter ilustratif pada contoh.

---

## 5. Aplikasi Deep Factorization Machine (DeepFM)

1. **Rekomendasi Film.** Memperkirakan kemungkinan pengguna memberi rating **4–5 (positif)** pada suatu film berdasarkan pola rating pengguna–film dalam data pelatihan.
2. **Rekomendasi Produk E-Commerce.** Menggunakan pasangan pengguna–produk sebagai fitur untuk memprediksi pembelian jika data menyediakan target pembelian dan contoh negatif yang sesuai.
3. **Rekomendasi Konten Digital.** Mempelajari preferensi pengguna terhadap musik, video, atau artikel dari pasangan pengguna–konten dengan label yang didefinisikan untuk aplikasi tersebut.
4. **Pemeringkatan Kandidat Item.** Mengodekan beberapa film kandidat untuk pengguna yang sama, menghitung logit setiap pasangan, lalu mengurutkan kandidat dari skor tertinggi. Sigmoid mempertahankan urutan tersebut.

Pada implementasi ini, `encodeDeepFM()` membentuk fitur dari **ID pengguna dan ID film**. Untuk menggunakan informasi seperti genre, diperlukan kolom fitur tambahan dan penyesuaian `numFeatures`.

---

## 6. Kelebihan dan Kekurangan Deep Factorization Machine (DeepFM)

| Kelebihan (*Pros*) | Kekurangan (*Cons*) |
| :--- | :--- |
| **Mempelajari Interaksi Fitur Orde Rendah dan Tinggi.** FM menangkap kontribusi individual dan interaksi pasangan fitur, sementara DNN mempelajari kombinasi fitur yang lebih kompleks. | **Rentan Overfitting.** Tabel embedding yang besar dan DNN berkapasitas tinggi dapat mempelajari pola yang terlalu spesifik, terutama ketika banyak kategori jarang muncul dalam data pelatihan. |
| **Menggunakan Embedding Bersama.** FM dan DNN mempelajari representasi fitur yang sama secara bersama-sama selama pelatihan. | **Membutuhkan Tuning Hiperparameter.** Dimensi embedding, jumlah dan lebar hidden layer, serta regularisasi memengaruhi kualitas prediksi dan biaya komputasi. |
| **Mendukung Beragam Fitur.** DeepFM dapat memanfaatkan fitur pengguna, item, dan konteks, seperti genre, kategori produk, atau waktu interaksi. | **Menghadapi Masalah Cold-Start.** ID baru belum memiliki embedding yang dipelajari dari histori interaksi. Kualitas prediksi awal bergantung pada fitur lain yang tersedia. |
| **Mempelajari Interaksi Fitur Secara Otomatis.** FM dan DNN dapat mempelajari kombinasi dari fitur yang tersedia tanpa harus mendefinisikan setiap kombinasi secara manual. | **Prediksi Sulit Diinterpretasikan.** Bobot linear FM dapat diperiksa, sedangkan kontribusi gabungan dari interaksi laten dan DNN lebih sulit dijelaskan untuk satu prediksi. |
