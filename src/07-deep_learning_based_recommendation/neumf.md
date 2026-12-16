## Neural Collaborative Filtering (NCF) dengan Neural Matrix Factorization (NeuMF)

**Neural Collaborative Filtering (NCF)** adalah pendekatan sistem rekomendasi berbasis *neural network* yang mempelajari pola interaksi antara pengguna (*user*) dan item tanpa membatasi hubungan keduanya pada perkalian titik (*dot product*) seperti *Matrix Factorization* (MF) klasik. Salah satu arsitektur NCF adalah **Neural Matrix Factorization (NeuMF)**, yang menggabungkan **Generalized Matrix Factorization (GMF)** untuk memodelkan interaksi laten secara elemen per elemen dan **Multi-Layer Perceptron (MLP)** untuk mempelajari pola interaksi nonlinier. Hasil kedua komponen digabungkan untuk menghasilkan satu nilai prediksi bagi setiap pasangan pengguna–item.

Pada implementasi `class NeuMF(nn.Module)`, model menerima indeks pengguna dan item, lalu menghasilkan **logit**. Probabilitas diperoleh dengan menerapkan fungsi *sigmoid* pada logit saat inferensi; selama pelatihan, `nn.BCEWithLogitsLoss()` menangani fungsi sigmoid secara internal.

> **Catatan:** Penggunaan **GPU direkomendasikan** untuk mempercepat proses pelatihan NeuMF, khususnya ketika jumlah data, dimensi embedding, atau jumlah eksperimen meningkat. Pelatihan tetap dapat dilakukan menggunakan **CPU**, tetapi biasanya membutuhkan waktu lebih lama. Jika komputer tidak memiliki GPU yang kompatibel, alternatifnya adalah menjalankan notebook melalui **Google Colab** atau **Kaggle Notebooks** dengan akselerator GPU, sesuai ketersediaan dan batas penggunaan masing-masing layanan.

---

## 1. Persamaan Model & Pemetaan Variabel Kode

Model NeuMF menggabungkan hasil GMF dan MLP menggunakan persamaan berikut:

$$
\begin{aligned}
\mathbf{g}_{ui} &= \mathbf{p}_{u}^{G} \odot \mathbf{q}_{i}^{G} \\
\mathbf{m}_{ui}^{(0)} &= [\mathbf{p}_{u}^{M};\mathbf{q}_{i}^{M}] \\
\mathbf{m}_{ui}^{(\ell)} &= \operatorname{Dropout}_{0.2}\!\left(\operatorname{ReLU}\!\left(\mathbf{W}_{\ell}\mathbf{m}_{ui}^{(\ell-1)}+\mathbf{b}_{\ell}\right)\right) \\
\mathbf{c}_{ui} &= [\mathbf{g}_{ui};\mathbf{m}_{ui}^{(L)}] \\
s_{ui} &= \mathbf{h}^{T}\mathbf{c}_{ui}+b \\
\hat{y}_{ui} &= \sigma(s_{ui}) = \frac{1}{1+e^{-s_{ui}}}
\end{aligned}
$$

Pada mode evaluasi (`model.eval()`), *dropout* dinonaktifkan sehingga hasil setiap hidden layer hanya melalui transformasi linear dan ReLU. Metode `forward()` mengembalikan $s_{ui}$ (**logit**), bukan $\hat{y}_{ui}$ (**probabilitas**).

### Notasi Umum: Pengguna, Item, dan Embedding

| Simbol Matematis | Variabel dalam Kode  | Penjelasan                                                          |
| :--------------- | :------------------- | :------------------------------------------------------------------ |
| $u$            | `userIds`          | Indeks pengguna yang akan diprediksi.                               |
| $i$            | `itemIds`          | Indeks item atau film yang akan diprediksi.                         |
| $U$            | `numUsers`         | Jumlah pengguna yang menentukan banyaknya baris embedding pengguna. |
| $I$            | `numItems`         | Jumlah item yang menentukan banyaknya baris embedding item.         |
| $d$            | `embeddingDim`     | Dimensi vektor laten pengguna dan item pada setiap komponen.        |
| $L$            | `len(hiddenUnits)` | Jumlah hidden layer pada jaringan MLP.                              |

### Notasi Generalized Matrix Factorization (GMF)

Komponen GMF memodelkan interaksi menggunakan perkalian elemen per elemen (*element-wise product*):

$$
\mathbf{g}_{ui}=\mathbf{p}_{u}^{G}\odot\mathbf{q}_{i}^{G}
$$

| Simbol Matematis       | Variabel dalam Kode                      | Penjelasan                                                |
| :--------------------- | :--------------------------------------- | :-------------------------------------------------------- |
| $\mathbf{p}_{u}^{G}$ | `gmfUser = self.gmfUserEmbed(userIds)` | Vektor embedding pengguna GMF berukuran $d$.            |
| $\mathbf{q}_{i}^{G}$ | `gmfItem = self.gmfItemEmbed(itemIds)` | Vektor embedding item GMF berukuran $d$.                |
| $\odot$              | `gmfUser * gmfItem`                    | Perkalian elemen pada posisi yang sama dari kedua vektor. |
| $\mathbf{g}_{ui}$    | `gmf`                                  | Representasi interaksi GMF berukuran $d$.               |

### Notasi Multi-Layer Perceptron (MLP)

Komponen MLP menggabungkan embedding pengguna dan item, kemudian memprosesnya melalui beberapa hidden layer:

$$
\mathbf{m}_{ui}^{(0)}=[\mathbf{p}_{u}^{M};\mathbf{q}_{i}^{M}]
$$

$$
\mathbf{m}_{ui}^{(\ell)}=\operatorname{Dropout}_{0.2}\left(\operatorname{ReLU}(\mathbf{W}_{\ell}\mathbf{m}_{ui}^{(\ell-1)}+\mathbf{b}_{\ell})\right)
$$

| Simbol Matematis                 | Variabel dalam Kode                      | Penjelasan                                                                            |
| :------------------------------- | :--------------------------------------- | :------------------------------------------------------------------------------------ |
| $\mathbf{p}_{u}^{M}$           | `mlpUser = self.mlpUserEmbed(userIds)` | Vektor embedding pengguna MLP yang terpisah dari GMF.                                 |
| $\mathbf{q}_{i}^{M}$           | `mlpItem = self.mlpItemEmbed(itemIds)` | Vektor embedding item MLP yang terpisah dari GMF.                                     |
| $[\,;\,]$                      | `torch.cat(..., dim=-1)`               | Operasi konkatenasi dua vektor pada dimensi fitur.                                    |
| $\mathbf{m}_{ui}^{(0)}$        | `mlpCombined`                          | Vektor masukan MLP berukuran $2d$.                                                  |
| $\mathbf{W}_{\ell}$            | `nn.Linear(...).weight`                | Matriks bobot pada hidden layer ke-$\ell$.                                          |
| $\mathbf{b}_{\ell}$            | `nn.Linear(...).bias`                  | Vektor bias pada hidden layer ke-$\ell$.                                            |
| $\operatorname{ReLU}$          | `nn.ReLU()`                            | Fungsi aktivasi nonlinier $\max(0,x)$.                                              |
| $\operatorname{Dropout}_{0.2}$ | `nn.Dropout(p=0.2)`                    | Menonaktifkan sebagian aktivasi secara acak saat training; tidak aktif saat evaluasi. |
| $\mathbf{m}_{ui}^{(L)}$        | `mlp = self.mlpNetwork(mlpCombined)`   | Representasi akhir MLP dengan dimensi `hiddenUnits[-1]`.                            |

### Notasi Neural Matrix Factorization (NeuMF)

Hasil GMF dan MLP digabungkan, kemudian dipetakan menjadi satu logit melalui layer linear:

$$
s_{ui}=\mathbf{h}^{T}[\mathbf{g}_{ui};\mathbf{m}_{ui}^{(L)}]+b
$$

$$
\hat{y}_{ui}=\sigma(s_{ui})
$$

| Simbol Matematis    | Variabel dalam Kode                       | Penjelasan                                                           |
| :------------------ | :---------------------------------------- | :------------------------------------------------------------------- |
| $\mathbf{c}_{ui}$ | `neumf = torch.cat([gmf, mlp], dim=-1)` | Representasi gabungan dengan dimensi $d+\texttt{hiddenUnits[-1]}$. |
| $\mathbf{h}$      | `self.output.weight`                    | Bobot linear yang menggabungkan seluruh fitur GMF dan MLP.           |
| $b$               | `self.output.bias`                      | Bias pada layer output NeuMF.                                        |
| $s_{ui}$          | `logits = self.output(neumf)`           | Skor prediksi mentah sebelum sigmoid.                                |
| $\sigma$          | `torch.sigmoid(logits)`                 | Fungsi yang mengubah logit menjadi probabilitas.                     |
| $\hat{y}_{ui}$    | `probabilities` (saat evaluasi)         | Probabilitas target positif untuk pasangan pengguna–item.           |

Dengan konfigurasi `embeddingDim=16` dan `hiddenUnits=(32, 16, 8)`, GMF menghasilkan **16 fitur**, MLP menghasilkan **8 fitur**, dan layer output menerima **24 fitur** untuk menghasilkan **1 logit**.

---

## 2. Cara Kerja Metode `forward(self, userIds, itemIds)`

Metode `forward()` menghitung interaksi pengguna–item melalui dua jalur paralel, yaitu GMF dan MLP. Seluruh operasi dapat diproses sekaligus untuk satu *batch* tanpa melakukan perulangan Python atas setiap pasangan pengguna–item.

Alur komputasi di dalam `forward(userIds, itemIds)`:

1. **`gmfUser` & `gmfItem`:** Mengambil embedding pengguna dan item dari `self.gmfUserEmbed` serta `self.gmfItemEmbed` dengan dimensi masing-masing $d$.
2. **`gmf`:** Menghitung $\mathbf{p}_{u}^{G}\odot\mathbf{q}_{i}^{G}$ menggunakan `gmfUser * gmfItem` untuk menghasilkan representasi GMF.
3. **`mlpUser` & `mlpItem`:** Mengambil embedding pengguna dan item dari tabel MLP yang parameternya **berbeda** dari embedding GMF.
4. **`mlpCombined`:** Menggabungkan kedua embedding MLP menggunakan `torch.cat([mlpUser, mlpItem], dim=-1)` sehingga dimensinya menjadi $2d$.
5. **`mlp`:** Memproses vektor gabungan melalui `self.mlpNetwork`, yang berisi urutan `nn.Linear`, `nn.ReLU`, dan `nn.Dropout(p=0.2)` pada setiap hidden layer.
6. **`neumf`:** Menggabungkan hasil GMF dan MLP menggunakan `torch.cat([gmf, mlp], dim=-1)` untuk membentuk representasi akhir berukuran $d+\texttt{hiddenUnits[-1]}$.
7. **`logits`:** Menghitung skor menggunakan `self.output(neumf)` dan menghapus dimensi terakhir dengan `squeeze(-1)` agar bentuk output menjadi `(batchSize,)`.

Konfigurasi `(32, 16, 8)` pada `hiddenUnits` berarti MLP memproses dimensi **32 → 32 → 16 → 8**, karena input awalnya merupakan konkatenasi dua embedding berdimensi 16. Penggunaan `nn.Dropout(p=0.2)` membantu regularisasi selama pelatihan, sedangkan `model.eval()` menonaktifkannya ketika validasi dan pengujian.

---

## 3. Proses Pelatihan dengan Adam, Binary Cross-Entropy, dan Early Stopping

Metode `forward()` hanya mendefinisikan proses prediksi. Pelatihan dilakukan melalui fungsi `trainNeuMF(model)` di luar kelas menggunakan **Adam** untuk memperbarui parameter embedding, bobot MLP, dan layer output berdasarkan *Binary Cross-Entropy* (BCE).

### Tujuan Pelatihan (Fungsi *Loss*)

Untuk setiap pasangan pengguna–item, model menghasilkan logit $s_{ui}$ dan target biner $y_{ui}\in\{0,1\}$. Fungsi `nn.BCEWithLogitsLoss()` menghitung:

$$
\ell(s_{ui},y_{ui})=-\left[y_{ui}\log\sigma(s_{ui})+(1-y_{ui})\log(1-\sigma(s_{ui}))\right]
$$

Untuk satu *batch* berisi $B$ sampel, loss rata-ratanya adalah:

$$
\mathcal{L}_{\mathrm{BCE}}=\frac{1}{B}\sum_{(u,i)\in\mathcal{B}}\ell(s_{ui},y_{ui})
$$

* **Target Positif ($y_{ui}=1$):** Pada pemrosesan dataset MovieLens yang digunakan, rating 4–5 dianggap sebagai interaksi yang disukai.
* **Target Negatif ($y_{ui}=0$):** Rating 1–2 dianggap sebagai interaksi yang tidak disukai, sedangkan rating 3 dikeluarkan sebagai nilai netral.
* **`BCEWithLogitsLoss`:** Menggabungkan sigmoid dan BCE secara numerik stabil. Oleh karena itu, `forward()` harus mengembalikan **logit**, bukan probabilitas sigmoid.
* **`weightDecay`:** Parameter `weight_decay` pada `torch.optim.Adam` memberikan regularisasi terhadap bobot selama pembaruan optimizer untuk membantu mengurangi *overfitting*.

### Langkah Pembaruan Parameter (Per Satu Batch)

Setiap batch dari `trainLoader` diproses melalui langkah berikut:

1. **`model.train()`:** Mengaktifkan mode pelatihan sehingga dropout bekerja pada hidden layer MLP.
2. **`userBatch`, `itemBatch`, `targetBatch`:** Memindahkan indeks pengguna, indeks item, dan target ke perangkat komputasi menggunakan `.to(device)`.
3. **`optimizer.zero_grad()`:** Mengosongkan gradien sebelum melakukan pembaruan parameter berikutnya.
4. **`logits` & `loss`:** Menjalankan `model(userBatch, itemBatch)` dan menghitung `criterion(logits, targetBatch)`.
5. **`loss.backward()`:** Menghitung gradien seluruh parameter yang berkontribusi terhadap prediksi melalui *backpropagation*.
6. **`optimizer.step()`:** Memperbarui embedding, bobot linear, dan bias menggunakan algoritma Adam.
7. **`trainLoss`:** Menjumlahkan `loss.item() * batchSize`, lalu membaginya dengan jumlah sampel training untuk memperoleh rata-rata loss tiap epoch.

### Validasi dan Early Stopping

Setelah setiap epoch, model dievaluasi menggunakan `model.eval()` dan `torch.no_grad()` untuk menghitung `valLoss` tanpa pembaruan parameter. Jika `valLoss` lebih rendah daripada `bestValLoss`, bobot model disimpan melalui `deepcopy(model.state_dict())` dan penghitung `patienceCounter` diatur kembali ke nol.

Jika validation loss tidak membaik selama **3 epoch berturut-turut** (`patience=3`), pelatihan dihentikan. Bobot dari epoch dengan validation loss terendah dipulihkan menggunakan `model.load_state_dict(bestModelState)`, sehingga evaluasi akhir dilakukan terhadap checkpoint terbaik, bukan sekadar epoch terakhir.

---

## 4. Contoh Hitungan Sederhana

Misalkan model memprediksi apakah **User 1** menyukai **Movie A**. Untuk mempermudah perhitungan, digunakan dimensi embedding $d=2$ dan satu hidden layer MLP dengan 2 neuron (`hiddenUnits=(2,)`). Contoh ini menggunakan bobot ilustratif dan dilakukan dalam **mode evaluasi**, sehingga dropout tidak aktif.

* **Embedding GMF:**

  * $\mathbf{p}_{u}^{G}=[0.8,\ 0.3]$
  * $\mathbf{q}_{i}^{G}=[0.9,\ 0.4]$
* **Embedding MLP:**

  * $\mathbf{p}_{u}^{M}=[0.2,\ 0.5]$
  * $\mathbf{q}_{i}^{M}=[0.6,\ 0.4]$
* **Parameter hidden layer MLP:**

  $$
  \mathbf{W}_{1}=\begin{bmatrix}0.5&0.2&0.1&0.4\\-0.3&0.6&0.2&0.1\end{bmatrix},\qquad\mathbf{b}_{1}=\begin{bmatrix}0.1\\-0.2\end{bmatrix}
  $$
* **Parameter output NeuMF:** $\mathbf{h}=[0.5,\ -0.4,\ 0.7,\ 0.3]$, $b=-0.1$.

**Langkah Perhitungan:**

   $$
      \begin{aligned}
      \mathbf{m}_{ui}^{(0)} &= [\mathbf{p}_{u}^{M};\mathbf{q}_{i}^{M}] \\
      \mathbf{m}_{ui}^{(\ell)} &= \operatorname{Dropout}_{0.2}\!\left(\operatorname{ReLU}\!\left(\mathbf{W}_{\ell}\mathbf{m}_{ui}^{(\ell-1)}+\mathbf{b}_{\ell}\right)\right) \\
      \mathbf{c}_{ui} &= [\mathbf{g}_{ui};\mathbf{m}_{ui}^{(L)}] \\
      s_{ui} &= \mathbf{h}^{T}\mathbf{c}_{ui}+b \\
      \hat{y}_{ui} &= \sigma(s_{ui}) = \frac{1}{1+e^{-s_{ui}}}
      \end{aligned}
   $$

1. **`gmf` (Interaksi GMF):**

   $$
   \mathbf{g}_{ui}=[0.8\times0.9,\ 0.3\times0.4]=[0.72,\ 0.12]
   $$
2. **`mlpCombined` (Input MLP):**

   $$
   \mathbf{m}_{ui}^{(0)}=[0.2,\ 0.5,\ 0.6,\ 0.4]
   $$
3. **`mlp` (Hidden Layer):**

   $$
   \mathbf{W}_{1}\mathbf{m}_{ui}^{(0)}+\mathbf{b}_{1}=[0.52,\ 0.20]
   $$

   $$
   \mathbf{m}_{ui}^{(1)}=\operatorname{ReLU}([0.52,\ 0.20])=[0.52,\ 0.20]
   $$
4. **`neumf` (Konkatenasi GMF dan MLP):**

   $$
   \mathbf{c}_{ui}=[0.72,\ 0.12,\ 0.52,\ 0.20]
   $$
5. **`logits` (Skor Mentah):**

   $$
   s_{ui}=(0.5\times0.72)+(-0.4\times0.12)+(0.7\times0.52)+(0.3\times0.20)-0.1=0.636
   $$
6. **`sigmoid` (Probabilitas Prediksi):**

   $$
   \hat{y}_{ui}=\sigma(0.636)=\frac{1}{1+e^{-0.636}}\approx\mathbf{0.6538}
   $$

Dengan ambang klasifikasi **0.5**, probabilitas $0.6538$ menghasilkan label prediksi **1 (positif)**. Nilai ini merupakan contoh ilustratif, bukan hasil pelatihan model MovieLens yang sebenarnya.

---

## 5. Aplikasi Neural Collaborative Filtering (NeuMF)

NeuMF dapat digunakan pada berbagai sistem rekomendasi yang merepresentasikan interaksi melalui pasangan identitas pengguna dan item:

1. **Rekomendasi Film:** Memperkirakan kemungkinan pengguna menyukai suatu film berdasarkan histori rating pengguna–film. Pada konfigurasi MovieLens ini, model membedakan rating **1–2 (negatif)** dan **4–5 (positif)**.
2. **Rekomendasi Produk E-Commerce:** Mempelajari kecenderungan interaksi pengguna–produk berdasarkan label biner, seperti pembelian atau tindakan tertentu, setelah definisi target dan proses sampling disesuaikan.
3. **Rekomendasi Konten Digital:** Memperkirakan ketertarikan pengguna terhadap video, musik, atau artikel dengan mempelajari pola interaksi sebelumnya.
4. **Pemeringkatan Kandidat Item:** Menghitung skor probabilitas untuk beberapa item yang sudah memiliki embedding terlatih, kemudian mengurutkannya sebagai kandidat rekomendasi bagi pengguna tertentu.

Pada implementasi ini, `forward()` hanya menerima **ID pengguna dan ID item**. Informasi tambahan seperti judul, genre, atau deskripsi film **tidak digunakan secara langsung**, sehingga model belum menangani pengguna atau item baru (*cold-start*) tanpa perubahan arsitektur atau strategi tambahan.

---

## 6. Kelebihan dan Kekurangan Neural Collaborative Filtering (NeuMF)

| Kelebihan (*Pros*) | Kekurangan (*Cons*) |
| :--- | :--- |
| **Memodelkan Interaksi Nonlinier.** MLP dapat mempelajari hubungan yang kompleks antara embedding pengguna dan item. | **Rentan Overfitting pada Data Terbatas.** Tabel embedding terpisah dan jaringan MLP menambah jumlah parameter. Embedding untuk pengguna atau item yang jarang berinteraksi lebih sulit dipelajari. |
| **Menggabungkan Dua Representasi Interaksi.** GMF menangkap interaksi antardimensi yang bersesuaian melalui perkalian elemen per elemen, sementara MLP dapat mempelajari hubungan lintas dimensi. | **Membutuhkan Tuning Hiperparameter.** Dimensi embedding, ukuran hidden layer, dan regularisasi memengaruhi kemampuan model untuk melakukan generalisasi. |
| **Mendukung Pembelajaran dari Umpan Balik Implisit.** Interaksi teramati seperti klik atau pembelian dapat digunakan sebagai contoh positif. Pasangan tanpa interaksi dapat disampel sebagai contoh negatif selama pelatihan. | **Menghadapi Masalah Cold-Start.** Pengguna atau item baru belum memiliki embedding yang dipelajari dari histori interaksi. |
| **Mendukung Pemeringkatan Personal.** Skor setiap pasangan pengguna–item dapat digunakan untuk mengurutkan kandidat dan memilih rekomendasi *top-K*. | **Menambah Biaya Pemeringkatan.** Cabang MLP perlu dievaluasi untuk setiap pasangan pengguna–item yang diberi skor, sehingga menilai seluruh katalog dapat memerlukan komputasi yang besar. |