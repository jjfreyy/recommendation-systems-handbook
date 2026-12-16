## Gated Recurrent Unit for Recommendation (GRU4Rec)

**Gated Recurrent Unit for Recommendation (GRU4Rec)** adalah model rekomendasi berbasis sesi (_session-based recommendation_) yang menggunakan **Gated Recurrent Unit (GRU)** untuk mempelajari pola interaksi item secara berurutan. Berbeda dengan BERT4Rec yang menggunakan Bidirectional Self-Attention, GRU4Rec memperbarui representasi _hidden state_ secara rekursif berdasarkan item saat ini dan representasi interaksi sebelumnya. Mekanisme **Reset Gate** dan **Update Gate** mengatur informasi historis yang digunakan untuk membentuk representasi baru. Selama pelatihan, model da pat menggunakan fungsi _ranking loss_ untuk mempelajari peringkat item berikutnya.

Pada implementasi `class GRU4Rec(nn.Module)`, metode `_sessionParallelBatches()` membentuk pasangan item input dan target dari beberapa sesi aktif secara paralel. Metode `forward()` menggunakan pengambilan bobot input berdasarkan indeks item, memprosesnya melalui `_gruCell()`, kemudian melakukan **Output Projection** untuk menghasilkan skor prediksi. Metode `fit()` menggunakan **In-Batch Negative Sampling**, **Bayesian Personalized Ranking (BPR) loss**, **Truncated Backpropagation Through Time (TBPTT)**, dan optimizer Adagrad. Metode `evaluate()` mengukur Recall@K dan MRR@K terhadap seluruh kandidat item. Saat inferensi, `predictNextItems()` mengambil skor pada langkah waktu terakhir untuk memprediksi dan mengurutkan kandidat item berikutnya.

> **Catatan:** Penggunaan **GPU direkomendasikan** untuk mempercepat proses pelatihan GRU4Rec, khususnya ketika dimensi hidden state, ukuran mini-batch, jumlah item, atau jumlah data meningkat. Pelatihan tetap dapat dilakukan menggunakan **CPU**, dan pada dataset kecil dapat cukup efisien karena komputasi rekursif dan overhead GPU. Jika komputer tidak memiliki GPU yang kompatibel, alternatifnya adalah menjalankan notebook melalui **Google Colab** atau **Kaggle Notebooks** dengan akselerator GPU, sesuai ketersediaan dan batas penggunaan masing-masing layanan.

---

## 1. Persamaan Model & Pemetaan Variabel Kode

Model GRU4Rec menggabungkan representasi input, Reset Gate, Update Gate, Candidate Hidden State, Current Hidden State, dan layer prediksi menggunakan persamaan berikut.

$$
\begin{aligned}
\mathbf x_t&=\operatorname{one\_hot}(i_t,m),\\
\mathbf h_0&=\mathbf 0_d,\\
\mathbf r_t&=\sigma(\mathbf W_r\mathbf x_t+\mathbf U_r\mathbf h_{t-1}),\\
\mathbf z_t&=\sigma(\mathbf W_z\mathbf x_t+\mathbf U_z\mathbf h_{t-1}),\\
\widehat{\mathbf h}_t&=\tanh\left(\mathbf W\mathbf x_t+\mathbf U(\mathbf r_t\odot\mathbf h_{t-1})\right),\\
\mathbf h_t&=(\mathbf 1-\mathbf z_t)\odot\mathbf h_{t-1}+\mathbf z_t\odot\widehat{\mathbf h}_t,\\
\mathbf o_t&=\mathbf W_o\mathbf h_t+\mathbf b_o.
\end{aligned}
$$

Indeks item dimulai dari 0 agar sesuai dengan pengindeksan PyTorch, sedangkan posisi sekuens pada persamaan dimulai dari 1. Setiap persamaan di atas berlaku untuk satu langkah waktu dalam satu sesi interaksi. Selama pelatihan, kode menghitung satu langkah waktu dari beberapa sesi aktif dalam satu mini-batch sekaligus.

Persamaan individual menggunakan konvensi vektor kolom. Pada perhitungan batched, representasi setiap sesi disimpan sebagai vektor baris sehingga matriks bobot dikalikan dalam orientasi transpose. Implementasi menggunakan satu GRU layer tanpa bias recurrent dan layer output linear dengan bias. Tidak diterapkan softmax pada skor prediksi.

Persamaan recurrent mengikuti [Hidasi et al. (2016), _Session-based Recommendations with Recurrent Neural Networks_, Bagian 3, Persamaan (2)–(5)](https://ar5iv.labs.arxiv.org/html/1511.06939). Representasi input dan arsitektur output merujuk pada Bagian 3.1, dua paragraf awal dan Gambar 1. Detail pengambilan bobot, inisialisasi, masking sampel negatif, optimasi, dan evaluasi pada pembahasan berikut disesuaikan dengan implementasi PyTorch dalam notebook ini, bukan reproduksi seluruh konfigurasi eksperimen pada paper asli. Konvensi update gate dan penempatan reset gate mengikuti persamaan paper tersebut, bukan persamaan internal `nn.GRU` PyTorch.

### Notasi Umum: Pengguna, Item, dan Sekuens Interaksi

Untuk pengguna $u$, riwayat interaksi diurutkan secara kronologis berdasarkan timestamp. Pada notebook ini, satu riwayat pengguna diperlakukan sebagai satu sesi untuk mempelajari prediksi item berikutnya.

$$
\begin{aligned}
\mathcal I&=\{0,1,\ldots,m-1\},\\
\mathcal S^{(s)}&=(i_1^{(s)},i_2^{(s)},\ldots,i_{T_s}^{(s)}),\\
\mathcal D&=(\mathcal S^{(1)},\mathcal S^{(2)},\ldots,\mathcal S^{(n)}),\\
\mathbf x^{(s)}&=(i_1^{(s)},\ldots,i_{T_s-1}^{(s)}),\\
\mathbf y^{(s)}&=(i_2^{(s)},\ldots,i_{T_s}^{(s)}).
\end{aligned}
$$

| Simbol Matematis   | Variabel dalam Kode                | Penjelasan                                                                     |
| :----------------- | :--------------------------------- | :----------------------------------------------------------------------------- |
| $u$                | `userId`                           | Indeks pengguna untuk mengelompokkan riwayat interaksi; bukan parameter model. |
| $\mathcal I$       | Seluruh ID item aktual             | Kumpulan item yang dapat diprediksi oleh model.                                |
| $m$                | `numItems`, `self.numItems`        | Jumlah seluruh item dalam katalog.                                             |
| $s$                | Indeks `session` dalam dataset     | Indeks sesi dalam kumpulan riwayat.                                            |
| $\mathcal D$       | `histories`, `dataset`, `sessions` | Kumpulan sekuens interaksi.                                                    |
| $n$                | `len(dataset)`                     | Jumlah sesi sebelum penyaringan sesi pendek.                                   |
| $\mathcal S^{(s)}$ | `session`                          | Sekuens item pada sesi ke-$s$.                                                 |
| $T_s$              | `len(session)`                     | Jumlah interaksi dalam sesi ke-$s$.                                            |
| $i_t^{(s)}$        | `session[t - 1]`                   | Indeks item pada posisi ke-$t$.                                                |
| $\mathbf x^{(s)}$  | `items[:-1]` pada `evaluate()`     | Sekuens indeks item input berukuran $(T_s-1,)$.                                |
| $\mathbf y^{(s)}$  | `items[1:]` pada `evaluate()`      | Sekuens indeks item target berukuran $(T_s-1,)$.                               |
| $d$                | `hiddenDim`, `self.hiddenDim`      | Dimensi representasi hidden state.                                             |
| $B$                | `batchSize` pada `fit()`           | Jumlah maksimum sesi aktif dalam satu mini-batch.                              |
| $B_k$              | `len(x)` pada mini-batch ke-$k$    | Jumlah sesi yang masih aktif, dengan $1\leq B_k\leq B$.                        |
| $k$                | Indeks iterasi mini-batch          | Nomor mini-batch; tidak harus sama dengan posisi interaksi dalam setiap sesi.  |

Sesi dengan kurang dari dua interaksi diabaikan selama pelatihan dan evaluasi karena tidak menghasilkan pasangan item input dan target. Tidak dilakukan padding, masking token, maupun pemotongan sekuens hingga panjang maksimum tertentu. Urutan interaksi dalam setiap sesi dipertahankan.

Misalnya, riwayat $(A,C,B)$ menghasilkan pasangan input-target $(A,C)$ dan $(C,B)$. Pada prediksi kedua, model telah memproses item $A$ dan $C$ sebelum memprediksi $B$. Untuk rekomendasi setelah seluruh riwayat tersebut, ketiga item digunakan sebagai input dan hanya skor pada langkah waktu terakhir yang diambil.

### Notasi Representasi Input dan Initial Hidden State

GRU4Rec dapat merepresentasikan item menggunakan _one-hot encoding_. Setiap item dipetakan ke vektor berukuran $m$ dengan satu elemen bernilai 1 sesuai indeks item, sedangkan elemen lainnya bernilai 0.

$$
\begin{aligned}
(\mathbf x_t)_j&=\begin{cases}1,&j=i_t,\\0,&j\neq i_t,\end{cases}\qquad 0\leq j<m,\\
\mathbf h_0&=\mathbf 0_d,\\
\mathbf a_{r,t}&=\mathbf W_r\mathbf x_t=\mathbf W_r[:,i_t],\\
\mathbf a_{z,t}&=\mathbf W_z\mathbf x_t=\mathbf W_z[:,i_t],\\
\mathbf a_{h,t}&=\mathbf W\mathbf x_t=\mathbf W[:,i_t].
\end{aligned}
$$

| Simbol Matematis  | Variabel dalam Kode                    | Penjelasan                                                                                       |
| :---------------- | :------------------------------------- | :----------------------------------------------------------------------------------------------- |
| $i_t$             | Elemen `x`                             | ID item yang sedang diproses.                                                                    |
| $j$               | Indeks item dalam katalog              | Indeks koordinat one-hot dari 0 hingga $m-1$.                                                    |
| $\mathbf x_t$     | Representasi implisit dari `x[t - 1]`  | Vektor one-hot berukuran $(m,)$. Kode tidak membentuk tensor ini secara eksplisit.               |
| $\mathbf h_0$     | `hiddenState` awal                     | Vektor hidden state berukuran $(d,)$; disimpan sebagai tensor $(1,d)$ pada pemrosesan satu sesi. |
| $\mathbf W_r$     | `self.resetGateInputWeight`            | Matriks bobot input reset gate berukuran $(d,m)$.                                                |
| $\mathbf W_z$     | `self.updateGateInputWeight`           | Matriks bobot input update gate berukuran $(d,m)$.                                               |
| $\mathbf W$       | `self.candidateHiddenStateInputWeight` | Matriks bobot input candidate hidden state berukuran $(d,m)$.                                    |
| $\mathbf a_{r,t}$ | `rgWeight`                             | Hasil proyeksi input reset gate berukuran $(d,)$.                                                |
| $\mathbf a_{z,t}$ | `ugWeight`                             | Hasil proyeksi input update gate berukuran $(d,)$.                                               |
| $\mathbf a_{h,t}$ | `chsWeight`                            | Hasil proyeksi input candidate hidden state berukuran $(d,)$.                                    |

Untuk sekuens sepanjang $T$, `torch.index_select(..., dim=1, index=x).mT` menghasilkan tiga matriks proyeksi input berukuran $(T,d)$. Pada pelatihan, ukuran setiap matriks menjadi $(B_k,d)$. Pengambilan kolom bobot secara langsung ekuivalen dengan perkalian matriks one-hot, tetapi tidak memerlukan alokasi matriks one-hot berukuran $(T,m)$ atau $(B_k,m)$.

Berbeda dengan BERT4Rec yang menggunakan item embedding dan positional embedding, implementasi GRU4Rec ini menggunakan tiga matriks bobot input terpisah. Informasi urutan diperoleh dari propagasi hidden state antar-langkah waktu, bukan dari positional embedding eksplisit.

### Notasi Reset Gate

Reset Gate menentukan seberapa besar informasi hidden state sebelumnya digunakan dalam pembentukan candidate hidden state. Fungsi sigmoid membatasi setiap koordinat gate dalam rentang $(0,1)$ secara matematis.

$$
\begin{aligned}
\sigma(a)&=\frac{1}{1+e^{-a}},\\
\mathbf r_t&=\sigma(\mathbf W_r\mathbf x_t+\mathbf U_r\mathbf h_{t-1}).
\end{aligned}
$$

| Simbol Matematis         | Variabel dalam Kode             | Penjelasan                                                      |
| :----------------------- | :------------------------------ | :-------------------------------------------------------------- |
| $\mathbf W_r$            | `self.resetGateInputWeight`     | Bobot input reset gate berukuran $(d,m)$.                       |
| $\mathbf U_r$            | `self.resetGateHiddenWeight`    | Bobot recurrent reset gate berukuran $(d,d)$.                   |
| $\mathbf W_r\mathbf x_t$ | `rgWeight`                      | Proyeksi item input.                                            |
| $\mathbf h_{t-1}$        | `hiddenStatePrev`               | Hidden state langkah waktu sebelumnya.                          |
| $a$                      | Elemen sebelum aktivasi sigmoid | Nilai skalar hasil penjumlahan proyeksi input dan hidden state. |
| $\sigma$                 | `torch.sigmoid(...)`            | Fungsi aktivasi yang menghasilkan koefisien gate.               |
| $\mathbf r_t$            | `resetGate`                     | Vektor reset gate berukuran $(d,)$.                             |

Jika suatu koordinat reset gate mendekati 0, koordinat hidden state sebelumnya yang bersesuaian ditekan sebelum proyeksi recurrent candidate. Jika mendekati 1, informasi pada koordinat tersebut diteruskan. Reset gate tidak secara langsung menghapus hidden state sebelumnya pada persamaan current hidden state.

### Notasi Update Gate

Update Gate menentukan proporsi informasi hidden state sebelumnya yang dipertahankan dan informasi candidate hidden state yang digunakan untuk memperbarui representasi.

$$
\mathbf z_t=\sigma(\mathbf W_z\mathbf x_t+\mathbf U_z\mathbf h_{t-1}).
$$

| Simbol Matematis         | Variabel dalam Kode           | Penjelasan                                     |
| :----------------------- | :---------------------------- | :--------------------------------------------- |
| $\mathbf W_z$            | `self.updateGateInputWeight`  | Bobot input update gate berukuran $(d,m)$.     |
| $\mathbf U_z$            | `self.updateGateHiddenWeight` | Bobot recurrent update gate berukuran $(d,d)$. |
| $\mathbf W_z\mathbf x_t$ | `ugWeight`                    | Proyeksi item input.                           |
| $\mathbf h_{t-1}$        | `hiddenStatePrev`             | Hidden state sebelumnya.                       |
| $\sigma$                 | `torch.sigmoid(...)`          | Fungsi aktivasi update gate.                   |
| $\mathbf z_t$            | `updateGate`                  | Vektor update gate berukuran $(d,)$.           |

Pada konvensi GRU4Rec yang digunakan dalam notebook ini, nilai update gate mendekati 0 mempertahankan hidden state sebelumnya, sedangkan nilai mendekati 1 mengutamakan candidate hidden state. Setiap koordinat dapat memiliki nilai update gate yang berbeda.

### Notasi Candidate Hidden State

Candidate Hidden State membentuk kandidat representasi baru berdasarkan item saat ini dan informasi hidden state sebelumnya yang telah disaring oleh reset gate.

$$
\begin{aligned}
\mathbf v_t&=\mathbf r_t\odot\mathbf h_{t-1},\\
\widehat{\mathbf h}_t&=\tanh(\mathbf W\mathbf x_t+\mathbf U\mathbf v_t),\\
\tanh(a)&=\frac{e^a-e^{-a}}{e^a+e^{-a}}.
\end{aligned}
$$

| Simbol Matematis        | Variabel dalam Kode                            | Penjelasan                                                        |
| :---------------------- | :--------------------------------------------- | :---------------------------------------------------------------- |
| $\mathbf W$             | `self.candidateHiddenStateInputWeight`         | Bobot input candidate hidden state berukuran $(d,m)$.             |
| $\mathbf U$             | `self.candidateHiddenStateHiddenWeight`        | Bobot recurrent candidate hidden state berukuran $(d,d)$.         |
| $\mathbf W\mathbf x_t$  | `chsWeight`                                    | Proyeksi item saat ini.                                           |
| $\odot$                 | Operator `*` antarvektor atau antartensor gate | Perkalian elemen yang bersesuaian.                                |
| $\mathbf v_t$           | `resetGate * hiddenStatePrev`                  | Informasi hidden state sebelumnya setelah penyaringan reset gate. |
| $\tanh$                 | `torch.tanh(...)`                              | Fungsi aktivasi nonlinier dengan rentang matematis $(-1,1)$.      |
| $\widehat{\mathbf h}_t$ | `candidateHiddenState`                         | Kandidat representasi baru berukuran $(d,)$.                      |

Reset gate diterapkan sebelum perkalian dengan matriks recurrent $\mathbf U$. Karena $\mathbf U$ dapat mencampurkan koordinat fitur laten, perubahan reset gate dapat memengaruhi beberapa koordinat candidate hidden state sekaligus. Jika hidden state sebelumnya bernilai nol, kontribusi recurrent pada candidate hidden state juga bernilai nol.

### Notasi Current Hidden State

Hidden state terbaru diperoleh melalui interpolasi linear antara hidden state sebelumnya dan candidate hidden state berdasarkan update gate.

$$
\begin{aligned}
\mathbf h_t&=(\mathbf 1-\mathbf z_t)\odot\mathbf h_{t-1}+\mathbf z_t\odot\widehat{\mathbf h}_t,\\
&=\mathbf h_{t-1}+\mathbf z_t\odot(\widehat{\mathbf h}_t-\mathbf h_{t-1}).
\end{aligned}
$$

| Simbol Matematis        | Variabel dalam Kode                                     | Penjelasan                                                   |
| :---------------------- | :------------------------------------------------------ | :----------------------------------------------------------- |
| $\mathbf 1$             | Nilai skalar `1` melalui broadcasting                   | Vektor satu berukuran $(d,)$.                                |
| $\mathbf 1-\mathbf z_t$ | `1 - updateGate`                                        | Bobot informasi hidden state sebelumnya.                     |
| $\mathbf h_{t-1}$       | `hiddenStatePrev`                                       | Representasi riwayat hingga langkah waktu sebelumnya.        |
| $\mathbf z_t$           | `updateGate`                                            | Bobot candidate hidden state.                                |
| $\widehat{\mathbf h}_t$ | `candidateHiddenState`                                  | Kandidat representasi baru.                                  |
| $\mathbf h_t$           | `currentHiddenState` pada `_gruCell()`                  | Hidden state terbaru berukuran $(d,)$.                       |
| Interpolasi linear      | Alternatif `hiddenStatePrev.lerp(...)` yang dikomentari | Formulasi ekuivalen secara matematis dengan persamaan utama. |

Dengan `hiddenDim=64`, setiap hidden state memiliki 64 koordinat yang diperbarui secara adaptif. Hidden state menjadi input recurrent pada langkah waktu berikutnya dan digunakan untuk menghitung skor prediksi item. Jalur langsung dari hidden state sebelumnya membantu propagasi informasi dan gradien, tetapi tidak menjamin seluruh informasi historis dapat dipertahankan.

### Notasi Session-Parallel Hidden State dan Batched GRU Computation

Pada pelatihan, GRU4Rec menyimpan hidden state dalam slot persisten. Setiap mini-batch memilih slot aktif, mereset slot yang memulai sesi baru, kemudian menghitung hidden state terbaru secara paralel.

$$
\begin{aligned}
\mathbf H^{(0)}&=\mathbf 0_{B\times d},\\
\mathbf P^{(k)}&=\mathbf H^{(k-1)}[\mathbf J^{(k)},:],\\
\mathbf H_{\mathrm{prev},a}^{(k)}&=\begin{cases}
\mathbf 0_d,&q_a^{(k)}=1,\\
\mathbf P_a^{(k)},&q_a^{(k)}=0,
\end{cases}\\
\mathbf R^{(k)}&=\sigma(\mathbf X^{(k)}\mathbf W_r^\top+\mathbf H_{\mathrm{prev}}^{(k)}\mathbf U_r^\top),\\
\mathbf Z^{(k)}&=\sigma(\mathbf X^{(k)}\mathbf W_z^\top+\mathbf H_{\mathrm{prev}}^{(k)}\mathbf U_z^\top),\\
\widehat{\mathbf H}^{(k)}&=\tanh\left(\mathbf X^{(k)}\mathbf W^\top+(\mathbf R^{(k)}\odot\mathbf H_{\mathrm{prev}}^{(k)})\mathbf U^\top\right),\\
\mathbf C^{(k)}&=(\mathbf 1-\mathbf Z^{(k)})\odot\mathbf H_{\mathrm{prev}}^{(k)}+\mathbf Z^{(k)}\odot\widehat{\mathbf H}^{(k)},\\
\mathbf H^{(k)}[\mathbf J^{(k)},:]&=\operatorname{sg}(\mathbf C^{(k)}).
\end{aligned}
$$

Baris persistent hidden state yang tidak termasuk dalam $\mathbf J^{(k)}$ mempertahankan nilai sebelumnya. Operator $\operatorname{sg}$ (_stop-gradient_) mempertahankan nilai pada forward computation, tetapi tidak meneruskan gradien ke computation graph yang menghasilkan nilai tersebut.

| Simbol Matematis                  | Variabel dalam Kode                    | Penjelasan                                                                 |
| :-------------------------------- | :------------------------------------- | :------------------------------------------------------------------------- |
| $\mathbf H^{(0)}$                 | `hiddenState` pada awal epoch          | Persistent hidden state awal berukuran $(B,d)$ dengan nilai nol.           |
| $\mathbf H^{(k-1)}$               | `hiddenState` sebelum pembaruan        | Buffer hidden state persisten sebelum mini-batch ke-$k$.                   |
| $a$                               | Indeks baris sesi aktif                | Posisi sesi dalam mini-batch, dari 1 hingga $B_k$.                         |
| $\mathbf J^{(k)}$                 | `slotIndices`                          | Indeks slot aktif berbasis 0 berukuran $(B_k,)$.                           |
| $q_a^{(k)}$                       | `resetMask[a - 1]`                     | Penanda awal sesi pada baris aktif ke-$a$.                                 |
| $\mathbf P^{(k)}$                 | `hiddenStateActive`                    | Hidden state dari slot aktif berukuran $(B_k,d)$.                          |
| $\mathbf H_{\mathrm{prev}}^{(k)}$ | `hiddenStatePrev`                      | Hidden state aktif setelah reset berukuran $(B_k,d)$.                      |
| $\mathbf X^{(k)}$                 | Representasi one-hot implisit dari `x` | Matriks input berukuran $(B_k,m)$ secara matematis.                        |
| $\mathbf R^{(k)}$                 | `resetGate`                            | Matriks reset gate berukuran $(B_k,d)$.                                    |
| $\mathbf Z^{(k)}$                 | `updateGate`                           | Matriks update gate berukuran $(B_k,d)$.                                   |
| $\widehat{\mathbf H}^{(k)}$       | `candidateHiddenState`                 | Matriks candidate hidden state berukuran $(B_k,d)$.                        |
| $\mathbf C^{(k)}$                 | `hiddenStateCurrent`                   | Matriks hidden state terbaru berukuran $(B_k,d)$.                          |
| $\operatorname{sg}$               | `hiddenStateCurrent.detach()`          | Memutus aliran gradien antar-mini-batch tanpa mengubah nilai hidden state. |
| $\mathbf H^{(k)}$                 | `hiddenState` setelah assignment       | Buffer hidden state berukuran $(B,d)$ setelah mini-batch.                  |

Dengan `batchSize=256` dan `hiddenDim=64`, persistent hidden state berukuran $(256,64)$. Pada mini-batch penuh, seluruh matriks gate dan current hidden state memiliki ukuran yang sama. Ketika jumlah sesi aktif berkurang, komputasi hanya dilakukan pada $B_k$ baris, sedangkan ukuran persistent hidden state tetap $(256,64)$.

Persamaan batched merupakan adaptasi vektor baris dari persamaan recurrent. Strategi pengelolaan slot merujuk pada [Hidasi et al. (2016), Bagian 3.1.1: Session-parallel mini-batches, paragraf utama dan Gambar 2](https://ar5iv.labs.arxiv.org/html/1511.06939). Assignment menggunakan `detach()` merupakan detail implementasi notebook.

### Notasi Gated Recurrent Unit for Recommendation (GRU4Rec)

Pada pemrosesan satu sekuens, setiap hidden state disimpan untuk membentuk matriks representasi riwayat. Layer output menghitung skor terhadap seluruh item aktual.

$$
\begin{aligned}
\mathbf H&=\begin{bmatrix}\mathbf h_1^\top\\\mathbf h_2^\top\\\vdots\\\mathbf h_T^\top\end{bmatrix},\\
\mathbf O&=\mathbf H\mathbf W_o^\top+\mathbf 1_T\mathbf b_o^\top.
\end{aligned}
$$

Selama pelatihan, proyeksi output dibatasi pada item target dari sesi aktif dalam mini-batch. Misalkan $\mathbf y^{(k)}$ adalah vektor indeks target dengan panjang $B_k$.

$$
\begin{aligned}
\mathbf W_A^{(k)}&=\mathbf W_o[\mathbf y^{(k)},:],\\
\mathbf b_A^{(k)}&=\mathbf b_o[\mathbf y^{(k)}],\\
\mathbf O^{(k)}&=\mathbf C^{(k)}(\mathbf W_A^{(k)})^\top+\mathbf 1_{B_k}(\mathbf b_A^{(k)})^\top,\\
p_a^{(k)}&=O_{aa}^{(k)}.
\end{aligned}
$$

| Simbol Matematis    | Variabel dalam Kode                          | Penjelasan                                                      |
| :------------------ | :------------------------------------------- | :-------------------------------------------------------------- |
| $T$                 | `len(x)` pada sequential computation         | Panjang input yang diproses, bukan selalu panjang seluruh sesi. |
| $\mathbf H$         | `hiddenState_ = torch.vstack(hiddenState_)`  | Matriks hidden state seluruh posisi berukuran $(T,d)$.          |
| $\mathbf W_o$       | `self.linOutput.weight`                      | Matriks bobot output berukuran $(m,d)$.                         |
| $\mathbf b_o$       | `self.linOutput.bias`                        | Vektor bias output berukuran $(m,)$.                            |
| $\mathbf 1_T$       | Broadcasting bias pada `self.linOutput(...)` | Vektor satu untuk menambahkan bias pada seluruh posisi.         |
| $\mathbf O$         | `scores = self.linOutput(hiddenState_)`      | Matriks skor seluruh kandidat item berukuran $(T,m)$.           |
| $\mathbf y^{(k)}$   | `y`                                          | Vektor ID target dari sesi aktif; dapat berisi ID berulang.     |
| $\mathbf W_A^{(k)}$ | `weightOutput = self.linOutput.weight[y]`    | Bobot item target berukuran $(B_k,d)$.                          |
| $\mathbf b_A^{(k)}$ | `biasOutput = self.linOutput.bias[y]`        | Bias item target berukuran $(B_k,)$.                            |
| $\mathbf C^{(k)}$   | `hiddenStateCurrent`                         | Hidden state terbaru dari setiap sesi aktif.                    |
| $\mathbf 1_{B_k}$   | Broadcasting `biasOutput`                    | Vektor satu untuk menambahkan bias pada seluruh baris skor.     |
| $\mathbf O^{(k)}$   | `scores` pada jalur session-parallel         | Matriks skor kandidat dalam mini-batch berukuran $(B_k,B_k)$.   |
| $p_a^{(k)}$         | `scoresPositive[a - 1]`                      | Skor item target aktual sesi ke-$a$, diambil dari diagonal.     |

Dengan `batchSize=256` dan `hiddenDim=64`, sampled output projection menghasilkan matriks skor berukuran $(256,256)$ pada mini-batch penuh. Pada sequential computation, ukuran output adalah $(T,m)$. Pengambilan sampel output mengurangi jumlah kandidat yang diberi skor selama pelatihan apabila ukuran mini-batch lebih kecil daripada jumlah item.

Metode `forward()` mengembalikan skor linear, bukan probabilitas. BPR loss menggunakan selisih skor antara item positif dan kandidat negatif secara langsung. Saat inferensi, skor tersebut juga dapat langsung diurutkan tanpa softmax. Pemilihan output linear merupakan konfigurasi notebook; paper asli membahas beberapa konfigurasi fungsi aktivasi output dan ranking loss.

---

## 2. Cara Kerja Metode `forward(self, hiddenState, x, y=None, resetMask=None, slotIndices=None)`

Sebelum `forward()` dipanggil selama pelatihan, `_sessionParallelBatches()` membentuk `x`, `y`, dan `slotIndices` bertipe `torch.long`, serta `resetMask` bertipe `torch.bool`. Setiap tensor berukuran `(B_k,)` dan ditempatkan pada perangkat komputasi model. Metode `fit()` menginisialisasi persistent hidden state berukuran `(batchSize, hiddenDim)` pada awal setiap epoch.

Metode `forward()` memiliki dua jalur komputasi. Jika salah satu dari `y`, `resetMask`, atau `slotIndices` bernilai `None`, kode memproses satu sekuens secara berurutan. Jika ketiganya diberikan, kode memproses satu mini-batch sesi aktif secara paralel. Sekuens input kosong menghasilkan `ValueError`.

Alur komputasi jalur sequential computation mengikuti urutan berikut.

1. **`rgWeights`, `ugWeights`, dan `chsWeights`** mengambil kolom bobot berdasarkan `x` melalui `torch.index_select(..., dim=1, index=x).mT`. Setiap hasil berukuran `(T, hiddenDim)`.
2. **`hiddenState_` dan `hiddenStateCurrent`** menyiapkan daftar representasi seluruh posisi dan hidden state awal yang diberikan kepada model.
3. **`zip(rgWeights, ugWeights, chsWeights)`** mengambil proyeksi input pada setiap langkah waktu. `_gruCell()` memperbarui `hiddenStateCurrent` berdasarkan item saat ini dan hidden state sebelumnya, kemudian hasilnya ditambahkan ke `hiddenState_`.
4. **`hiddenState_ = torch.vstack(hiddenState_)`** menggabungkan seluruh hidden state menjadi matriks berukuran `(T, hiddenDim)`.
5. **`scores = self.linOutput(hiddenState_)`** menghitung skor seluruh item pada setiap posisi. Hasilnya berukuran `(T, numItems)`.
6. **`return hiddenState_, scores`** mengembalikan matriks hidden state dan skor prediksi tanpa menerapkan softmax.

Alur komputasi jalur session-parallel mini-batches mengikuti urutan berikut.

1. **`hiddenStateActive`** mengambil hidden state sesi aktif melalui `hiddenState[slotIndices, :]`. Hasilnya berukuran `(B_k, hiddenDim)`.
2. **`hiddenStatePrev`** menggunakan `masked_fill(resetMask.unsqueeze(1), 0)` untuk mereset baris hidden state yang memulai sesi baru. Slot sesi yang masih berlanjut mempertahankan nilai sebelumnya.
3. **`hiddenStateCurrent`** menggunakan `_gruCell()` dengan tiga hasil input weight lookup dan `hiddenStatePrev` untuk menghitung hidden state terbaru seluruh sesi aktif.
4. **`hiddenState[slotIndices, :]`** menyimpan `hiddenStateCurrent.detach()` pada slot yang bersesuaian. Nilai hidden state disimpan tanpa membawa computation graph ke mini-batch berikutnya. Tensor `hiddenStateCurrent` asli tetap terhubung dengan graph untuk backpropagation pada mini-batch saat ini.
5. **`weightOutput` dan `biasOutput`** mengambil parameter output berdasarkan ID target `y`. Hasilnya berukuran `(B_k, hiddenDim)` dan `(B_k,)`.
6. **`scores`** menghitung `hiddenStateCurrent @ weightOutput.mT + biasOutput`, menghasilkan matriks berukuran `(B_k, B_k)`.
7. **`return scores`** mengembalikan skor sampled output. Elemen diagonal merupakan skor item positif dan kandidat negatif ditentukan kemudian melalui negative sample mask pada `fit()`.

Setiap `_gruCell(rgWeight, ugWeight, chsWeight, hiddenStatePrev)` melakukan komputasi berikut.

1. **`resetGate`** menghitung `torch.sigmoid(rgWeight + hiddenStatePrev @ self.resetGateHiddenWeight.mT)` untuk menentukan informasi historis yang digunakan pada candidate hidden state.
2. **`updateGate`** menghitung `torch.sigmoid(ugWeight + hiddenStatePrev @ self.updateGateHiddenWeight.mT)` untuk menentukan proporsi pembaruan hidden state.
3. **`candidateHiddenState`** menghitung `torch.tanh(chsWeight + (resetGate * hiddenStatePrev) @ self.candidateHiddenStateHiddenWeight.mT)` untuk membentuk kandidat representasi baru.
4. **`currentHiddenState`** menggabungkan hidden state sebelumnya dan candidate hidden state melalui `(1 - updateGate) * hiddenStatePrev + updateGate * candidateHiddenState`. Alternatif `lerp()` bersifat ekuivalen secara matematis, tetapi kode mempertahankan bentuk persamaan eksplisit.
5. **`return currentHiddenState`** mengembalikan hidden state terbaru yang digunakan untuk propagasi recurrent dan perhitungan skor.

Konfigurasi `hiddenDim=64` dan `batchSize=256` menghasilkan bentuk tensor pada mini-batch penuh dan sequential computation sebagai berikut.

| Variabel dalam Kode                          | Pelatihan (Mini-Batch Penuh) | Evaluasi dan Prediksi (Satu Sekuens)                 |
| :------------------------------------------- | :--------------------------- | :--------------------------------------------------- |
| `x`                                          | $(256,)$                     | $(T,)$                                               |
| `y`                                          | $(256,)$                     | Tidak diberikan pada `forward()`                     |
| `resetMask`, `slotIndices`                   | $(256,)$                     | Tidak diberikan                                      |
| `hiddenState`                                | $(256,64)$                   | $(1,64)$                                             |
| `hiddenStateActive`, `hiddenStatePrev`       | $(256,64)$                   | Hidden state sebelumnya $(1,64)$ pada setiap langkah |
| Proyeksi input tiga gate/candidate           | $(256,64)$                   | $(T,64)$ sebelum iterasi; $(64,)$ per posisi         |
| `resetGate`, `updateGate`                    | $(256,64)$                   | $(1,64)$ per posisi                                  |
| `candidateHiddenState`, hidden state terbaru | $(256,64)$                   | $(1,64)$ per posisi                                  |
| `hiddenState_` setelah `vstack()`            | Tidak digunakan              | $(T,64)$                                             |
| Bobot output yang digunakan                  | $(256,64)$                   | $(m,64)$                                             |
| Bias output yang digunakan                   | $(256,)$                     | $(m,)$                                               |
| `scores`                                     | $(256,256)$                  | $(T,m)$                                              |

Jumlah sesi aktif pada mini-batch terakhir dapat kurang dari 256. Seluruh sesi diproses tanpa padding dengan mempertahankan indeks slot asli. Pada evaluasi, $T=T_s-1$ karena interaksi terakhir berfungsi sebagai target terakhir; pada prediksi item berikutnya, $T$ adalah panjang riwayat yang diberikan kepada `predictNextItems()`.

---

## 3. Proses Pelatihan dengan Adagrad, BPR, dan Session-Parallel Mini-Batches

Metode `fit(dataset, batchSize, epochs, ...)` melatih GRU4Rec dengan **Adagrad**, learning rate awal `optimLr=1e-2`, `optimEps=1e-10`, `optimLrDecay=0.0`, `optimWeightDecay=0.0`, ukuran mini-batch maksimum 128, dan 50 epoch secara default. Model mengoptimalkan ranking loss menggunakan skor item target dari sesi aktif, bukan memprediksi nilai rating atau menghitung probabilitas atas seluruh katalog.

### Pembentukan Session-Parallel Mini-Batches dan Negative Sampling

Pada awal setiap epoch, `_sessionParallelBatches()` mengambil maksimal $B$ sesi dengan panjang minimal dua interaksi. Setiap slot aktif menyimpan pasangan sesi dan posisi interaksi saat ini. Misalkan pada mini-batch ke-$k$, sesi pada baris aktif ke-$a$ adalah $s_a^{(k)}$ dengan posisi input $t_a^{(k)}$.

$$
\begin{aligned}
x_a^{(k)}&=i_{t_a^{(k)}}^{(s_a^{(k)})},\\
y_a^{(k)}&=i_{t_a^{(k)}+1}^{(s_a^{(k)})},\\
q_a^{(k)}&=\mathbb 1[t_a^{(k)}=1],\\
M_{ab}^{(k)}&=\mathbb 1[y_a^{(k)}\neq y_b^{(k)}],\\
n_a^{(k)}&=\sum_{b=1}^{B_k}M_{ab}^{(k)},\\
\mathcal V^{(k)}&=\{a:1\leq a\leq B_k,\ n_a^{(k)}>0\}.
\end{aligned}
$$

| Simbol Matematis               | Variabel dalam Kode                             | Penjelasan                                                                                |
| :----------------------------- | :---------------------------------------------- | :---------------------------------------------------------------------------------------- |
| $s_a^{(k)}$                    | `session` dalam `activeSessions`                | Sesi yang ditempatkan pada slot aktif terkait.                                            |
| $t_a^{(k)}$                    | `position + 1`                                  | Posisi interaksi berbasis 1 dalam sesi.                                                   |
| $a,b$                          | Indeks baris/kolom mini-batch                   | Sesi yang diberi prediksi dan posisi kandidat target dalam mini-batch.                    |
| $x_a^{(k)}$                    | `x[a - 1]`                                      | ID item input pada sesi aktif ke-$a$.                                                     |
| $y_a^{(k)}$                    | `y[a - 1]`                                      | ID item target berikutnya.                                                                |
| $q_a^{(k)}$                    | `resetMask[a - 1]`                              | Penanda reset ketika sesi berada pada posisi awal.                                        |
| $\mathbb 1[\cdot]$             | Hasil perbandingan boolean                      | Fungsi indikator bernilai 1 jika kondisi benar dan 0 jika salah.                          |
| $\mathbf M^{(k)}$              | `negativeSampleMask = y[:, None] != y[None, :]` | Mask boolean kandidat negatif berukuran $(B_k,B_k)$.                                      |
| $n_a^{(k)}$                    | `negativeSampleCount[a - 1]`                    | Jumlah kandidat negatif valid pada baris ke-$a$.                                          |
| $\mathcal V^{(k)}$             | `validSessions = negativeSampleCount > 0`       | Himpunan baris sesi yang memiliki sampel negatif, direpresentasikan sebagai mask boolean. |
| $\lvert\mathcal V^{(k)}\rvert$ | `validSessionsSum`                              | Jumlah baris valid yang digunakan dalam loss.                                             |

- **Target Positif** adalah item aktual pada posisi setelah input, bukan item dengan nilai rating tinggi secara eksplisit.
- **Kandidat Negatif** berasal dari item target sesi lain dalam mini-batch. Pemilihan ini berkaitan dengan frekuensi kemunculan item sebagai target, tetapi distribusinya juga bergantung pada susunan sesi dan mini-batch.
- **Duplicate-Positive Masking** mengabaikan seluruh kandidat dengan ID sama seperti target positif baris tersebut, termasuk elemen diagonal.
- **Duplicate Negative Candidates** tetap diperhitungkan sebagai posisi kandidat terpisah apabila ID negatif yang sama muncul beberapa kali. Tidak dilakukan deduplikasi seluruh target.
- **Session Replacement** mengganti sesi yang selesai dengan sesi berikutnya pada slot yang sama. Jika tidak ada sesi pengganti, slot dihapus dari daftar sesi aktif.

Misalnya, jika `y=[2,3,2]`, negative sample mask dan jumlah sampel negatif valid adalah

$$
\mathbf M=\begin{bmatrix}0&1&0\\1&0&1\\0&1&0\end{bmatrix},\qquad
\mathbf n=\begin{bmatrix}1\\2\\1\end{bmatrix}.
$$

Ketiga sesi valid, tetapi baris kedua menghitung item 2 dua kali sebagai kandidat negatif. Masking berdasarkan ID hanya mencegah konflik dengan target positif saat ini; item yang pernah diinteraksikan pengguna masih dapat muncul sebagai kandidat negatif jika ID-nya berbeda dari target saat ini.

Strategi session-parallel dan pengambilan sampel output merujuk pada [Hidasi et al. (2016), Bagian 3.1.1–3.1.2](https://ar5iv.labs.arxiv.org/html/1511.06939). Pengaturan generator, duplicate-positive masking, dan penanganan mini-batch tanpa negatif pada notebook merupakan detail implementasi. Urutan sesi mengikuti urutan dataset yang diberikan; generator tidak melakukan pengacakan sesi.

Pada implementasi ini, setiap ID film dalam riwayat diperlakukan sebagai interaksi. Nilai rating tidak diberikan kepada model sebagai fitur maupun target regresi. Jika riwayat dibentuk dari seluruh rating MovieLens 100K tanpa penyaringan rating, seluruh interaksi tersebut diperlakukan sebagai feedback implisit.

### Tujuan Pelatihan (Fungsi _Loss_)

Untuk setiap baris sesi aktif, model membandingkan skor item positif dengan skor kandidat negatif melalui Bayesian Personalized Ranking (BPR) loss.

$$
\begin{aligned}
p_a^{(k)}&=O_{aa}^{(k)},\\
D_{ab}^{(k)}&=p_a^{(k)}-O_{ab}^{(k)},\\
Q_{ab}^{(k)}&=\sigma(D_{ab}^{(k)}),\\
E_{ab}^{(k)}&=-\log Q_{ab}^{(k)}=\operatorname{softplus}(-D_{ab}^{(k)}),\\
\operatorname{softplus}(v)&=\log(1+e^v),\\
\widetilde E_{ab}^{(k)}&=M_{ab}^{(k)}E_{ab}^{(k)}.
\end{aligned}
$$

Loss setiap sesi dihitung menggunakan rata-rata seluruh kandidat negatif valid. Sesi tanpa kandidat negatif valid memiliki kontribusi nol dan tidak dimasukkan ke penyebut mini-batch loss.

$$
\begin{aligned}
L_a^{(k)}&=\frac{\sum_{b=1}^{B_k}\widetilde E_{ab}^{(k)}}{\max(n_a^{(k)},1)},\\
\mathcal L_{\mathrm{BPR}}^{(k)}&=\frac{\sum_{a=1}^{B_k}L_a^{(k)}}{|\mathcal V^{(k)}|},\qquad |\mathcal V^{(k)}|>0.
\end{aligned}
$$

| Simbol Matematis                  | Variabel dalam Kode                                 | Penjelasan                                                                                                        |
| :-------------------------------- | :-------------------------------------------------- | :---------------------------------------------------------------------------------------------------------------- |
| $\mathbf O^{(k)}$                 | `scores`                                            | Matriks skor kandidat berukuran $(B_k,B_k)$.                                                                      |
| $p_a^{(k)}$                       | `scoresPositive[a - 1]`                             | Skor target positif pada baris ke-$a$.                                                                            |
| $\mathbf D^{(k)}$                 | `pairwiseScoresDiff`                                | Matriks selisih skor positif dan kandidat berukuran $(B_k,B_k)$.                                                  |
| $\mathbf Q^{(k)}$                 | `pairwisePreferenceProbability` (dikomentari)       | Probabilitas preferensi positif terhadap kandidat berdasarkan sigmoid, bukan probabilitas next-item atas katalog. |
| $\mathbf E^{(k)}$                 | `pairwiseBPRLoss = F.softplus(-pairwiseScoresDiff)` | Matriks loss pasangan sebelum masking.                                                                            |
| $v$                               | Elemen `-pairwiseScoresDiff`                        | Argumen skalar fungsi softplus.                                                                                   |
| $\widetilde{\mathbf E}^{(k)}$     | `maskedPairwiseBPRLoss`                             | Matriks loss setelah masking kandidat tidak valid.                                                                |
| $n_a^{(k)}$                       | `negativeSampleCount[a - 1]`                        | Jumlah kandidat negatif valid pada sesi aktif ke-$a$.                                                             |
| $\max(n_a^{(k)},1)$               | `negativeSampleCount.clamp_min(1)`                  | Penyebut aman untuk mencegah pembagian dengan nol.                                                                |
| $L_a^{(k)}$                       | `bprLossAverage[a - 1]`                             | Rata-rata BPR loss satu baris sesi, bernilai nol untuk sesi tanpa negatif (dengan skor hingga).                   |
| $\lvert\mathcal V^{(k)}\rvert$    | `validSessions.sum()`                               | Jumlah sesi aktif yang berkontribusi pada rata-rata loss.                                                         |
| $\mathcal L_{\mathrm{BPR}}^{(k)}$ | `bprLoss`, `loss`                                   | Skalar rata-rata BPR loss mini-batch.                                                                             |

- **`F.softplus(-pairwiseScoresDiff)`** menghitung formulasi yang ekuivalen secara matematis dengan `-torch.log(torch.sigmoid(pairwiseScoresDiff))`, tetapi lebih stabil secara numerik. Dua operasi terpisah tersebut dikomentari dalam kode karena sigmoid dapat membulatkan hasil ke nol dan menyebabkan `log(0)`.
- **`negativeSampleMask * pairwiseBPRLoss`** menghilangkan kontribusi pasangan yang tidak valid dengan asumsi loss pasangan bernilai hingga.
- **`negativeSampleCount.clamp_min(1)`** memungkinkan komputasi seluruh baris tanpa boolean indexing yang mengubah ukuran tensor.
- **`validSessions.sum()`** memastikan penyebut mini-batch loss hanya mencakup sesi yang memiliki negatif. Jika tidak ada sesi valid, `_calculateBprLoss()` mengembalikan `None` sebelum melakukan pembagian.

Semakin tinggi skor positif relatif terhadap skor negatif, semakin kecil loss pasangan. Untuk selisih nol, loss pasangan adalah $\log 2\approx0.693147$. BPR tidak berubah jika seluruh skor dalam satu baris ditambahkan konstanta yang sama. Karena itu, skor prediksi tidak perlu ditafsirkan sebagai probabilitas atau rating.

Formulasi BPR per sesi merujuk pada [Hidasi et al. (2016), Bagian 3.1.3: Ranking loss, butir BPR dan persamaan loss tanpa nomor](https://ar5iv.labs.arxiv.org/html/1511.06939). Penggunaan softplus, masking kandidat berulang yang sama dengan target, dan rata-rata antarbaris valid merupakan adaptasi pada notebook ini.

### Inisialisasi Parameter Model

Sebelum pelatihan, `GRU4Rec` menginisialisasi seluruh matriks bobot menggunakan distribusi Xavier uniform (_Glorot initialization_), dengan `gain=1.0`. Bias output diinisialisasi dengan nilai nol.

$$
\begin{aligned}
w&\sim\mathcal U(-a,a),\\
a&=\sqrt{\frac{6}{\operatorname{fan\_in}+\operatorname{fan\_out}}},\\
\mathbf b_o&=\mathbf 0_m.
\end{aligned}
$$

| Simbol Matematis          | Variabel dalam Kode                             | Penjelasan                                                        |
| :------------------------ | :---------------------------------------------- | :---------------------------------------------------------------- |
| $w$                       | Elemen `parameter` dengan `parameter.ndim >= 2` | Elemen dari enam matriks bobot GRU atau matriks bobot output.     |
| $\mathcal U(-a,a)$        | `nn.init.xavier_uniform_(parameter)`            | Distribusi uniform dengan batas bawah dan atas simetris.          |
| $a$                       | Dihitung oleh `nn.init.xavier_uniform_()`       | Batas maksimum magnitudo inisialisasi.                            |
| $\operatorname{fan\_in}$  | Jumlah kolom matriks bobot                      | Dimensi input proyeksi.                                           |
| $\operatorname{fan\_out}$ | Jumlah baris matriks bobot                      | Dimensi output proyeksi.                                          |
| $\mathbf b_o$             | `self.linOutput.bias`                           | Vektor bias output yang diinisialisasi dengan `nn.init.zeros_()`. |

Fungsi `self._initWeights()` dipanggil setelah seluruh parameter didaftarkan pada `__init__()`. Enam matriks GRU yang awalnya dialokasikan melalui `torch.zeros()` kemudian diisi menggunakan Xavier uniform; bobot dan bias `nn.Linear` juga diinisialisasi ulang. Dengan demikian, model tidak memulai pelatihan dengan seluruh bobot GRU bernilai nol.

Jumlah parameter yang dipelajari adalah

$$
N_{\mathrm{param}}=3dm+3d^2+md+m=4dm+3d^2+m.
$$

Tiga matriks input memiliki ukuran $(d,m)$, tiga matriks recurrent memiliki ukuran $(d,d)$, sedangkan layer output memiliki bobot $(m,d)$ dan bias $(m,)$. Tidak terdapat bias GRU, weight tying, atau embedding pengguna yang eksplisit dalam implementasi ini.

Rumus inisialisasi merujuk pada [dokumentasi PyTorch `torch.nn.init.xavier_uniform_`](https://docs.pytorch.org/docs/2.13/nn.init.html#torch.nn.init.xavier_uniform_), paragraf definisi distribusi dan persamaan batas $a$. Xavier initialization membantu mengendalikan skala awal bobot, tetapi tidak menjamin bebas dari saturasi atau masalah gradien selama pelatihan.

### Truncated Backpropagation Through Time (TBPTT)

Hidden state terbaru disimpan untuk digunakan pada mini-batch berikutnya, tetapi computation graph diputus menggunakan `detach()`. Misalkan $f_\Theta$ adalah fungsi GRU cell dengan parameter recurrent $\Theta$.

$$
\begin{aligned}
\mathbf h_t&=f_\Theta(\mathbf x_t,\operatorname{sg}(\mathbf h_{t-1})),\\
\operatorname{sg}(\mathbf h_{t-1})&=\mathbf h_{t-1}\quad\text{(forward)},\\
\frac{\partial\operatorname{sg}(\mathbf h_{t-1})}{\partial\mathbf h_{t-1}}&=\mathbf 0_{d\times d}\quad\text{(backward)}.
\end{aligned}
$$

Untuk memperlihatkan perbedaan dengan full BPTT, pada dua langkah waktu dengan parameter yang sama dan loss langkah kedua $L^{(2)}$ diperoleh

$$
\begin{aligned}
\left.\frac{dL^{(2)}}{d\Theta}\right|_{\mathrm{full}}
&=\frac{\partial L^{(2)}}{\partial\mathbf h_2}\frac{\partial\mathbf h_2}{\partial\Theta}
+\frac{\partial L^{(2)}}{\partial\mathbf h_2}\frac{\partial\mathbf h_2}{\partial\mathbf h_1}\frac{\partial\mathbf h_1}{\partial\Theta},\\
\left.\frac{dL^{(2)}}{d\Theta}\right|_{\mathrm{TBPTT}}
&=\frac{\partial L^{(2)}}{\partial\mathbf h_2}\frac{\partial\mathbf h_2}{\partial\Theta}.
\end{aligned}
$$

| Simbol Matematis                          | Variabel dalam Kode                             | Penjelasan                                                                                              |
| :---------------------------------------- | :---------------------------------------------- | :------------------------------------------------------------------------------------------------------ |
| $f_\Theta$                                | `_gruCell(...)` beserta proyeksi input          | Fungsi komputasi recurrent yang menggunakan parameter GRU.                                              |
| $\Theta$                                  | Enam parameter bobot GRU                        | Kumpulan parameter recurrent; dapat dipandang sebagai vektor parameter untuk penulisan turunan.         |
| $\operatorname{sg}$                       | `hiddenStateCurrent.detach()`                   | Operator pemutus aliran gradien yang mempertahankan nilai.                                              |
| $L^{(2)}$                                 | Loss pada langkah waktu kedua                   | Loss yang digunakan untuk memperlihatkan jalur gradien.                                                 |
| $\partial L^{(2)}/\partial\mathbf h_2$    | Gradien dari output projection dan ranking loss | Sensitivitas loss terhadap hidden state saat ini.                                                       |
| $\partial\mathbf h_2/\partial\Theta$      | Jalur gradien melalui GRU cell saat ini         | Pengaruh langsung parameter pada hidden state saat ini dengan hidden state sebelumnya dianggap konstan. |
| $\partial\mathbf h_2/\partial\mathbf h_1$ | Jalur recurrent antarlangkah waktu              | Pengaruh hidden state sebelumnya pada hidden state saat ini.                                            |
| $\partial\mathbf h_1/\partial\Theta$      | Jalur gradien melalui GRU cell sebelumnya       | Kontribusi yang diputus pada TBPTT satu langkah.                                                        |

Persamaan turunan di atas merupakan ilustrasi rantai gradien untuk parameter recurrent, bukan perhitungan gradien lengkap seluruh mini-batch. Pada implementasi aktual, parameter dapat berubah setiap kali `optimizer.step()` dipanggil, sehingga perbandingan full BPTT dengan TBPTT harus dilakukan tanpa mengubah parameter di tengah graph yang masih digunakan.

Dengan truncation window satu langkah waktu, gradien tetap dapat memperbarui bobot recurrent karena hidden state sebelumnya masih digunakan sebagai input numerik. Detachment berbeda dengan reset: reset mengubah nilai hidden state menjadi nol, sedangkan detachment hanya memutus graph. Referensi: [PyTorch `Tensor.detach()`](https://docs.pytorch.org/docs/stable/generated/torch.Tensor.detach.html), definisi tensor hasil detach; dan [Dive into Deep Learning, Bagian Backpropagation Through Time](https://d2l.ai/chapter_recurrent-neural-networks/bptt.html), pembahasan truncated backpropagation. Bentuk turunan dua langkah merupakan penjabaran chain rule untuk implementasi ini.

### Langkah Pembaruan Parameter (Per Satu Mini-Batch)

Adagrad mempertahankan akumulasi kuadrat gradien setiap parameter. Misalkan $\boldsymbol\theta$ merupakan satu tensor parameter dan $q$ merupakan indeks pembaruan optimizer, bukan nomor mini-batch yang selalu bertambah.

$$
\begin{aligned}
\mathbf A_0&=\mathbf 0,\\
\mathbf g_q&=\nabla_{\boldsymbol\theta}\mathcal L_{\mathrm{BPR}}^{(k)}+\lambda\boldsymbol\theta_{q-1},\\
\eta_q&=\frac{\eta}{1+(q-1)\delta},\\
\mathbf A_q&=\mathbf A_{q-1}+\mathbf g_q\odot\mathbf g_q,\\
\boldsymbol\theta_q&=\boldsymbol\theta_{q-1}-\eta_q\frac{\mathbf g_q}{\sqrt{\mathbf A_q}+\epsilon}.
\end{aligned}
$$

| Simbol Matematis      | Variabel dalam Kode                                                           | Penjelasan                                                            |
| :-------------------- | :---------------------------------------------------------------------------- | :-------------------------------------------------------------------- |
| $\boldsymbol\theta$   | Parameter dari `self.parameters()`                                            | Tensor bobot GRU, bobot output, atau bias output yang dipelajari.     |
| $q$                   | Langkah optimizer pada batch dengan loss valid                                | Indeks pembaruan yang dimulai dari 1.                                 |
| $\mathbf g_q$         | Gradien dari `loss.backward()` dengan penyesuaian weight decay oleh optimizer | Gradien yang digunakan Adagrad.                                       |
| $\lambda$             | `optimWeightDecay`                                                            | Koefisien regularisasi L2; default 0.                                 |
| $\eta$                | `optimLr`                                                                     | Learning rate awal; default 0.01.                                     |
| $\delta$              | `optimLrDecay`                                                                | Faktor penurunan learning rate per langkah optimizer; default 0.      |
| $\eta_q$              | Dihitung oleh Adagrad                                                         | Learning rate setelah penyesuaian lr decay.                           |
| $\mathbf A_q$         | State `sum` dalam optimizer                                                   | Akumulator kuadrat gradien dengan bentuk yang sama seperti parameter. |
| $\epsilon$            | `optimEps`                                                                    | Konstanta kecil pada penyebut; default $10^{-10}$.                    |
| $\boldsymbol\theta_q$ | Parameter setelah `optimizer.step()`                                          | Parameter yang telah diperbarui.                                      |

Akar kuadrat, pembagian, dan kuadrat pada persamaan Adagrad dilakukan secara elemen. Rumus mengikuti [dokumentasi PyTorch `torch.optim.Adagrad`](https://docs.pytorch.org/docs/2.13/generated/torch.optim.Adagrad.html), algoritma tanpa nomor setelah deskripsi kelas dan bagian Parameters (`lr`, `lr_decay`, `weight_decay`, `initial_accumulator_value`, `eps`). Pada kode, nilai default initial accumulator adalah 0. Optimizer dibuat sekali sebelum perulangan epoch.

1. **`self.train()`** mengaktifkan mode pelatihan. `optimizer` menginisialisasi state Adagrad sebelum seluruh epoch dimulai.
2. **`hiddenState`, `totalLoss`, dan `numOfValidSessions`** diinisialisasi ulang pada awal epoch. Parameter model dan state optimizer tidak direset.
3. **`x`, `y`, `resetMask`, dan `slotIndices`** diperoleh melalui `_sessionParallelBatches(dataset, batchSize, device)`.
4. **`optimizer.zero_grad()`** mengosongkan gradien dari iterasi sebelumnya.
5. **`scores`** dihitung melalui `self.forward(hiddenState, x, y, resetMask=resetMask, slotIndices=slotIndices)`. Hidden state persisten diperbarui melalui assignment tensor yang telah di-detach.
6. **`scoresPositive`, `negativeSampleMask`, `negativeSampleCount`, dan `validSessions`** menentukan skor positif, mask kandidat negatif, jumlah negatif, dan sesi valid.
7. **`loss`** dihitung melalui `_calculateBprLoss(...)`. Jika `loss is None`, mini-batch dilewati untuk keperluan backpropagation dan optimasi, tetapi hidden state telah diperbarui oleh `forward()`.
8. **`loss.backward()`** menghitung gradien terhadap enam matriks bobot GRU serta bobot dan bias layer output. Gradien dari mini-batch saat ini tidak mengalir melalui computation graph mini-batch sebelumnya.
9. **`optimizer.step()`** memperbarui parameter model dan akumulator kuadrat gradien menggunakan Adagrad.
10. **`totalLoss` dan `numOfValidSessions`** mengakumulasi `loss.detach() * validSessionsSum` dan jumlah baris valid. Akumulator berupa tensor skalar pada perangkat model dan dikonversi menjadi nilai Python setelah seluruh mini-batch selesai.

Untuk $D$ mini-batch dalam satu epoch, misalkan $\mathcal K$ adalah himpunan indeks mini-batch dengan loss terdefinisi. Rata-rata loss dihitung menggunakan persamaan berikut.

$$
\begin{aligned}
v_k&=|\mathcal V^{(k)}|,\\
\mathcal K&=\{k:1\leq k\leq D,\ v_k>0\},\\
\mathcal L_{\mathrm{epoch}}&=\frac{\sum_{k\in\mathcal K}v_k\mathcal L_{\mathrm{BPR}}^{(k)}}{\sum_{k\in\mathcal K}v_k}.
\end{aligned}
$$

| Simbol Matematis                                          | Variabel dalam Kode                                   | Penjelasan                                                            |
| :-------------------------------------------------------- | :---------------------------------------------------- | :-------------------------------------------------------------------- |
| $D$                                                       | Jumlah iterasi `_sessionParallelBatches()`            | Jumlah mini-batch dalam satu epoch.                                   |
| $k$                                                       | Indeks mini-batch                                     | Mini-batch yang sedang diproses.                                      |
| $v_k$                                                     | `validSessionsSum`                                    | Jumlah baris sesi valid pada mini-batch ke-$k$.                       |
| $\mathcal K$                                              | Mini-batch yang tidak dilewati oleh `if loss is None` | Himpunan mini-batch dengan loss valid.                                |
| $\mathcal L_{\mathrm{BPR}}^{(k)}$                         | `loss`                                                | Rata-rata BPR loss mini-batch ke-$k$.                                 |
| $\sum_{k\in\mathcal K}v_k\mathcal L_{\mathrm{BPR}}^{(k)}$ | `totalLoss`                                           | Akumulasi loss berbobot jumlah sampel valid.                          |
| $\sum_{k\in\mathcal K}v_k$                                | `numOfValidSessions`                                  | Jumlah seluruh sampel valid dalam satu epoch, bukan jumlah sesi unik. |
| $\mathcal L_{\mathrm{epoch}}$                             | `trainLoss`                                           | Rata-rata training loss yang disimpan dalam `trainLossHistory`.       |

Jika tidak terdapat sampel valid dalam satu epoch, `trainLoss` bernilai `None` dan progress bar menampilkan `N/A`. Penggunaan rata-rata berbobot memastikan setiap kasus prediksi valid memiliki bobot yang sama pada pelaporan epoch, meskipun jumlah sesi aktif berbeda antar-mini-batch. Karena parameter diperbarui sepanjang epoch, nilai tersebut merupakan rata-rata loss selama proses optimasi, bukan loss seluruh dataset pada satu keadaan parameter yang tetap.

### Evaluasi dan Prediksi Item Berikutnya

Metode `evaluate(dataset, K)` mengaktifkan mode evaluasi melalui `self.eval()` dan menonaktifkan pencatatan gradien melalui `@torch.inference_mode()`. Setiap sesi diproses secara independen dengan hidden state awal bernilai nol. Berbeda dengan pelatihan, seluruh kandidat item dalam katalog diberi skor dan tidak diperlukan negative sampling.

Untuk setiap sesi dengan panjang $T_s\geq2$, input berisi $T_s-1$ item pertama dan target berisi $T_s-1$ item terakhir. Misalkan $O_{tj}^{(s)}$ adalah skor item $j$ pada langkah waktu $t$, dan $y_t^{(s)}$ adalah ID item target.

$$
\begin{aligned}
p_t^{(s)}&=O_{t,y_t^{(s)}}^{(s)},\\
\rho_t^{(s)}&=\sum_{j=0}^{m-1}\mathbb 1[O_{tj}^{(s)}\geq p_t^{(s)}],\\
a_t^{(s)}&=\mathbb 1[\rho_t^{(s)}\leq K],\\
r_t^{\mathrm{RR},(s)}&=\frac{a_t^{(s)}}{\rho_t^{(s)}}.
\end{aligned}
$$

Kode menggunakan _conservative tie handling_: seluruh item yang memiliki skor lebih besar atau sama dengan skor target diperhitungkan dalam peringkatnya. Skor target sendiri termasuk dalam perbandingan, sehingga peringkat minimum adalah 1 untuk skor hingga. Peringkat dihitung tanpa mengurutkan seluruh katalog.

$$
\begin{aligned}
N&=\sum_{s:T_s\geq2}(T_s-1),\\
\operatorname{Recall@K}&=\frac{1}{N}\sum_{s:T_s\geq2}\sum_{t=1}^{T_s-1}a_t^{(s)},\\
\operatorname{MRR@K}&=\frac{1}{N}\sum_{s:T_s\geq2}\sum_{t=1}^{T_s-1}r_t^{\mathrm{RR},(s)}.
\end{aligned}
$$

| Simbol Matematis                  | Variabel dalam Kode                      | Penjelasan                                                                                |
| :-------------------------------- | :--------------------------------------- | :---------------------------------------------------------------------------------------- |
| $\mathbf O^{(s)}$                 | `scores`                                 | Skor seluruh item berukuran $(T_s-1,m)$.                                                  |
| $y_t^{(s)}$                       | `y[t - 1]`                               | ID target berikutnya pada langkah waktu $t$.                                              |
| $p_t^{(s)}$                       | `yScores = scores.gather(1, y[:, None])` | Skor target aktual; tensor `yScores` berukuran $(T_s-1,1)$.                               |
| $\rho_t^{(s)}$                    | `yRank = (scores >= yScores).sum(1)`     | Peringkat target berdasarkan conservative tie handling.                                   |
| $K$                               | `K`                                      | Batas peringkat yang diperhitungkan dalam evaluasi.                                       |
| $a_t^{(s)}$                       | `hits = yRank <= K`                      | Indikator keberhasilan target berada dalam top-K.                                         |
| $r_t^{\mathrm{RR},(s)}$           | `rr = hits / yRank`                      | Reciprocal rank, bernilai nol jika target di luar top-K.                                  |
| $N$                               | `N`                                      | Jumlah seluruh kasus prediksi, termasuk prediksi yang gagal.                              |
| $\sum_{s,t}a_t^{(s)}$             | `numOfHits`                              | Jumlah prediksi yang berhasil.                                                            |
| $\sum_{s,t}r_t^{\mathrm{RR},(s)}$ | `rrSum`                                  | Akumulasi reciprocal rank seluruh prediksi.                                               |
| $\operatorname{Recall@K}$         | `recall`                                 | Proporsi target dalam K peringkat teratas; setara Hit Rate@K untuk satu target per kasus. |
| $\operatorname{MRR@K}$            | `mrr`                                    | Rata-rata reciprocal rank terpotong pada K.                                               |

Jika $N=0$, metode mengembalikan `(None, None)`. Recall@K dan MRR@K berada pada rentang $[0,1]$, serta MRR@K tidak melebihi Recall@K. Evaluasi sequential, Recall@20, dan MRR@20 merujuk pada [Hidasi et al. (2016), Bagian 4: Experiments, paragraf prosedur evaluasi dan paragraf panjang daftar rekomendasi](https://ar5iv.labs.arxiv.org/html/1511.06939). Persamaan di atas mengadaptasi definisi tersebut untuk cutoff umum dan aturan tie pada kode.

Metode `predictNextItems(x, topk, excludeSeen)` menggunakan seluruh sekuens input sepanjang $T$ dan mengambil skor terakhir. Jika item yang telah diinteraksikan ingin dikecualikan, skor item tersebut diganti dengan $-\infty$ sebelum Top-K.

$$
\begin{aligned}
\widetilde o_{T,j}&=\begin{cases}
-\infty,&\text{excludeSeen=True dan }j\in\mathcal S,\\
o_{T,j},&\text{selainnya},
\end{cases}\\
\mathcal I_{\mathrm{rec}}&=\operatorname{TopK}(\widetilde{\mathbf o}_T,K).
\end{aligned}
$$

| Simbol Matematis            | Variabel dalam Kode | Penjelasan                                                        |
| :-------------------------- | :------------------ | :---------------------------------------------------------------- |
| $\mathcal S$                | `x`                 | Seluruh riwayat interaksi yang diberikan pada inferensi.          |
| $\mathbf o_T$               | `scores[-1]`        | Vektor skor item setelah interaksi terakhir.                      |
| $\widetilde{\mathbf o}_T$   | `scoresFinal`       | Salinan skor terakhir setelah exclusion mask jika diaktifkan.     |
| $K$                         | `topk`              | Jumlah maksimum rekomendasi yang diminta, dengan $1\leq K\leq m$. |
| $\mathcal I_{\mathrm{rec}}$ | `itemIndices`       | Indeks kandidat dengan skor tertinggi setelah penyaringan.        |
| Skor rekomendasi            | `itemScores`        | Skor yang bersesuaian dengan indeks rekomendasi.                  |

Jika `excludeSeen=True`, hasil dengan skor `-torch.inf` disaring setelah `torch.topk()` sehingga jumlah rekomendasi dapat kurang dari `topk`. Parameter `batchSize` pada `predictNextItems()` belum digunakan karena fungsi tersebut memproses satu sekuens. Tensor input perlu berada pada perangkat yang sesuai dengan parameter model. Metode `evaluate()` tidak mengecualikan item yang telah diinteraksikan agar target berulang tetap dapat dievaluasi.

Pada konfigurasi notebook yang menggunakan `gru4Rec.fit(histories, ...)` dan `gru4Rec.evaluate(histories, K)`, hasil evaluasi merupakan **in-sample evaluation**. Metode `fit()` tidak melakukan validasi atau early stopping secara otomatis. Untuk mengukur generalisasi, dataset evaluasi perlu dipisahkan secara kronologis dari data pelatihan. Pada skenario riwayat pengguna, target yang ditahan tidak boleh ikut melatih model, dan evaluasi harus membedakan konteks yang sudah diketahui dari target yang benar-benar ditahan. Untuk skenario session-based murni, sesi lengkap dapat dipisahkan berdasarkan waktu sebagaimana prosedur pada paper asli. Katalog dan pemetaan ID harus konsisten antara pelatihan dan evaluasi.

---

## 4. Contoh Hitungan Sederhana

Misalkan model mempelajari pola interaksi beberapa sesi dengan memprediksi item berikutnya. Untuk mempermudah perhitungan, digunakan 4 film, `hiddenDim=2`, `batchSize=2`, dan `optimLr=0.01`. Parameter berikut dipilih untuk ilustrasi.

- **Kumpulan item:** $\mathcal I=\{A,B,C,D\}$ dengan indeks masing-masing $0,1,2,3$.
- **Kumpulan sesi:** $\mathcal D=((A,C,B),(B,D),(D,A,C))$ atau `[[0, 2, 1], [1, 3], [3, 0, 2]]`.
- **Initial hidden state:** $\mathbf h_0=[0,0]^\top$ pada setiap sesi baru.
- **Parameter Reset Gate:** matriks $\mathbf W_r$ dan $\mathbf U_r$ ditentukan di bawah.
- **Parameter Update Gate:** matriks $\mathbf W_z$ dan $\mathbf U_z$ ditentukan di bawah.
- **Parameter Candidate Hidden State:** matriks $\mathbf W$ dan $\mathbf U$ ditentukan di bawah.
- **Parameter layer output:** matriks $\mathbf W_o$ dan bias $\mathbf b_o$ ditentukan di bawah.

$$
\begin{aligned}
\mathbf W_r&=\begin{bmatrix}0.8&0.1&0.2&0.8\\0.1&0.8&0.8&0.2\end{bmatrix},&
\mathbf U_r&=\begin{bmatrix}0.5&0.2\\0.3&0.7\end{bmatrix},\\
\mathbf W_z&=\begin{bmatrix}0.3&0.5&0.7&0.2\\0.6&0.2&0.4&0.8\end{bmatrix},&
\mathbf U_z&=\begin{bmatrix}0.4&0.3\\0.2&0.5\end{bmatrix},\\
\mathbf W&=\begin{bmatrix}0.4&0.7&0.3&0.5\\-0.2&0.6&0.8&0.1\end{bmatrix},&
\mathbf U&=\begin{bmatrix}0.6&0.2\\0.3&0.5\end{bmatrix}.
\end{aligned}
$$

$$
\mathbf W_o=\begin{bmatrix}0.5&0.2\\0.1&0.7\\0.4&-0.3\\0.8&0.6\end{bmatrix},\qquad
\mathbf b_o=\begin{bmatrix}0.01\\-0.02\\0.03\\0.04\end{bmatrix}.
$$

Bobot ditentukan secara manual untuk mempermudah perhitungan, bukan diambil dari Xavier initialization. Contoh dimulai dari parameter tersebut; evaluasi dengan parameter tetap dan pelatihan dengan pembaruan Adagrad dibedakan secara eksplisit. Hasil numerik dibulatkan menjadi enam angka desimal, sedangkan perhitungan berikutnya menggunakan nilai sebelum pembulatan.

**Langkah Perhitungan:**

1. **`x`, `y`, `resetMask`, dan `slotIndices` (Session-Parallel Mini-Batches).** Bentuk pasangan item input dan target dengan maksimal dua sesi aktif. Pada awal epoch, slot 0 memuat sesi $(A,C,B)$ dan slot 1 memuat sesi $(B,D)$.

   | Mini-Batch | `x`      | `y`      | `resetMask`     | `slotIndices` |
   | :--------- | :------- | :------- | :-------------- | :------------ |
   | 1          | `[0, 1]` | `[2, 3]` | `[True, True]`  | `[0, 1]`      |
   | 2          | `[2, 3]` | `[1, 0]` | `[False, True]` | `[0, 1]`      |
   | 3          | `[0]`    | `[2]`    | `[False]`       | `[1]`         |

   Sesi $(B,D)$ selesai setelah mini-batch pertama, sehingga slot 1 diganti dengan sesi $(D,A,C)$. Setelah mini-batch kedua, slot 0 dihapus dari daftar aktif. Persistent hidden state tetap berukuran $(2,2)$ meskipun mini-batch terakhir hanya memiliki satu sesi aktif.

2. **`hiddenStatePrev` dan Input Weight Lookup (Representasi Input).** Pada mini-batch pertama, kedua sesi berada pada posisi awal sehingga hidden state sebelumnya bernilai nol.

   $$
   \mathbf H_{\mathrm{prev}}^{(1)}=\begin{bmatrix}0&0\\0&0\end{bmatrix},\qquad
   \mathbf X^{(1)}=\begin{bmatrix}1&0&0&0\\0&1&0&0\end{bmatrix}.
   $$

   Proyeksi input diperoleh dengan mengambil kolom indeks 0 dan 1 dari masing-masing matriks bobot.

   $$
   \begin{aligned}
   \mathbf X^{(1)}\mathbf W_r^\top&=\begin{bmatrix}0.8&0.1\\0.1&0.8\end{bmatrix},\\
   \mathbf X^{(1)}\mathbf W_z^\top&=\begin{bmatrix}0.3&0.6\\0.5&0.2\end{bmatrix},\\
   \mathbf X^{(1)}\mathbf W^\top&=\begin{bmatrix}0.4&-0.2\\0.7&0.6\end{bmatrix}.
   \end{aligned}
   $$

   Ketiga hasil proyeksi memiliki ukuran $(2,2)$. Kode tidak membentuk $\mathbf X^{(1)}$ secara eksplisit karena hasilnya dapat diperoleh langsung melalui `torch.index_select(...).mT`.

3. **`resetGate` (Reset Gate).** Hitung kontribusi input dan hidden state sebelumnya, kemudian terapkan sigmoid.

   $$
   \begin{aligned}
   \mathbf R^{(1)}&=\sigma(\mathbf X^{(1)}\mathbf W_r^\top+\mathbf H_{\mathrm{prev}}^{(1)}\mathbf U_r^\top)\\
   &=\sigma\begin{pmatrix}0.8&0.1\\0.1&0.8\end{pmatrix}\\
   &\approx\begin{bmatrix}0.689974&0.524979\\0.524979&0.689974\end{bmatrix}.
   \end{aligned}
   $$

   Sebagai contoh, $\sigma(0.8)=1/(1+e^{-0.8})\approx0.689974$. Meskipun reset gate tidak bernilai nol, hasil perkalian gate dengan hidden state sebelumnya tetap nol karena seluruh sesi baru saja dimulai.

4. **`updateGate` (Update Gate).** Hitung proporsi pembaruan representasi dari masing-masing sesi.

   $$
   \begin{aligned}
   \mathbf Z^{(1)}&=\sigma(\mathbf X^{(1)}\mathbf W_z^\top+\mathbf H_{\mathrm{prev}}^{(1)}\mathbf U_z^\top)\\
   &\approx\begin{bmatrix}0.574443&0.645656\\0.622459&0.549834\end{bmatrix}.
   \end{aligned}
   $$

   Pada koordinat pertama sesi pertama, update gate $0.574443$ memberikan bobot sekitar 57.4% kepada candidate hidden state dan sisanya kepada hidden state sebelumnya.

5. **`candidateHiddenState` (Candidate Hidden State).** Gabungkan proyeksi input dengan proyeksi hidden state yang telah disaring reset gate.

   $$
   \begin{aligned}
   \widehat{\mathbf H}^{(1)}&=\tanh\left(\mathbf X^{(1)}\mathbf W^\top+(\mathbf R^{(1)}\odot\mathbf H_{\mathrm{prev}}^{(1)})\mathbf U^\top\right)\\
   &=\tanh\begin{pmatrix}0.4&-0.2\\0.7&0.6\end{pmatrix}\\
   &\approx\begin{bmatrix}0.379949&-0.197375\\0.604368&0.537050\end{bmatrix}.
   \end{aligned}
   $$

6. **`hiddenStateCurrent` dan `hiddenState` (Current dan Persistent Hidden State).** Gabungkan candidate hidden state dengan hidden state sebelumnya.

   $$
   \begin{aligned}
   \mathbf C^{(1)}&=(\mathbf 1-\mathbf Z^{(1)})\odot\mathbf H_{\mathrm{prev}}^{(1)}+\mathbf Z^{(1)}\odot\widehat{\mathbf H}^{(1)}\\
   &\approx\begin{bmatrix}0.218259&-0.127437\\0.376194&0.295288\end{bmatrix}.
   \end{aligned}
   $$

   Misalnya, koordinat pertama pada sesi pertama adalah $(1-0.574443)\times0+0.574443\times0.379949\approx0.218259$.

   Simpan hasil tersebut melalui `hiddenState[slotIndices, :] = hiddenStateCurrent.detach()`.

   $$
   \mathbf H^{(1)}=\operatorname{sg}(\mathbf C^{(1)})\approx\begin{bmatrix}0.218259&-0.127437\\0.376194&0.295288\end{bmatrix}.
   $$

   Nilai hidden state persisten dan current hidden state sama, tetapi hanya current hidden state yang tetap terhubung dengan computation graph saat pelatihan.

7. **`weightOutput`, `biasOutput`, dan `scores` (Sampled Output Projection).** Karena target mini-batch pertama adalah $(C,D)$, ambil bobot dan bias output untuk indeks 2 dan 3.

   $$
   \mathbf W_A^{(1)}=\begin{bmatrix}0.4&-0.3\\0.8&0.6\end{bmatrix},\qquad
   \mathbf b_A^{(1)}=\begin{bmatrix}0.03\\0.04\end{bmatrix}.
   $$

   $$
   \begin{aligned}
   \mathbf O^{(1)}&=\mathbf C^{(1)}(\mathbf W_A^{(1)})^\top+\mathbf 1_2(\mathbf b_A^{(1)})^\top\\
   &\approx\begin{bmatrix}0.155535&0.138145\\0.091891&0.518128\end{bmatrix}.
   \end{aligned}
   $$

   Sebagai contoh, skor positif sesi pertama adalah $0.218259\times0.4+(-0.127437)\times(-0.3)+0.03\approx0.155535$. Kolom pertama mewakili film $C$, sedangkan kolom kedua mewakili film $D$.

8. **`scoresPositive`, `negativeSampleMask`, dan `negativeSampleCount` (Positive dan Negative Samples).** Ambil diagonal matriks skor dan bentuk mask berdasarkan perbedaan ID target.

   $$
   \mathbf p^{(1)}\approx\begin{bmatrix}0.155535\\0.518128\end{bmatrix},\qquad
   \mathbf M^{(1)}=\begin{bmatrix}0&1\\1&0\end{bmatrix},\qquad
   \mathbf n^{(1)}=\begin{bmatrix}1\\1\end{bmatrix}.
   $$

   Kedua baris memiliki satu kandidat negatif sehingga $|\mathcal V^{(1)}|=2$ dan `validSessions=[True, True]`.

9. **`pairwiseScoresDiff`, `pairwiseBPRLoss`, dan `loss` (Bayesian Personalized Ranking).** Hitung selisih skor positif dan kandidat, kemudian hitung softplus dari selisih negatif.

   $$
   \begin{aligned}
   \mathbf D^{(1)}&\approx\begin{bmatrix}0&0.017389\\0.426237&0\end{bmatrix},\\
   \mathbf E^{(1)}&\approx\begin{bmatrix}0.693147&0.684490\\0.502569&0.693147\end{bmatrix},\\
   \widetilde{\mathbf E}^{(1)}&\approx\begin{bmatrix}0&0.684490\\0.502569&0\end{bmatrix}.
   \end{aligned}
   $$

   $$
   \begin{aligned}
   L_1^{(1)}&\approx0.684490/1=0.684490,\\
   L_2^{(1)}&\approx0.502569/1=0.502569,\\
   \mathcal L_{\mathrm{BPR}}^{(1)}&\approx\frac{0.684490+0.502569}{2}\approx\mathbf{0.593529}.
   \end{aligned}
   $$

   Skor positif kedua sesi lebih tinggi daripada kandidat negatifnya, tetapi loss belum mendekati nol karena margin peringkat masih terbatas. Perhitungan loss pada kode dilakukan melalui `F.softplus()` tanpa menghitung sigmoid dan logaritma secara terpisah.

10. **`loss.backward()` dan `optimizer.step()` (Adagrad).** Hitung gradien mini-batch pertama. Sebagai ilustrasi, gradien matriks candidate input weight adalah

    $$
    \nabla_{\mathbf W}\mathcal L_{\mathrm{BPR}}^{(1)}\approx
    \begin{bmatrix}0.048724&-0.031215&0&0\\0.138399&-0.069549&0&0\end{bmatrix}.
    $$

    Dengan learning rate 0.01, akumulator awal nol, weight decay nol, dan lr decay nol, elemen $W_{1,0}$ (baris pertama, kolom item 0) diperbarui sebagai berikut.

    $$
    \begin{aligned}
    g_1&\approx0.048724,\\
    A_1&=0+g_1^2\approx0.002374,\\
    W_{1,0}^{\mathrm{baru}}&=0.4-0.01\frac{g_1}{\sqrt{A_1}+10^{-10}}\approx0.390000.
    \end{aligned}
    $$

    Parameter lain diperbarui melalui aturan yang sama. Hidden state yang disimpan tetap berasal dari forward sebelum optimizer update, bukan hasil perhitungan ulang menggunakan parameter baru.

11. **Mini-Batch Berikutnya (Session Replacement dan Training Loss).** Pada mini-batch kedua, slot 0 mempertahankan hidden state sesi pertama, sedangkan slot 1 direset karena memulai sesi baru.

    $$
    \mathbf H_{\mathrm{prev}}^{(2)}\approx\begin{bmatrix}0.218259&-0.127437\\0&0\end{bmatrix}.
    $$

    Untuk sesi pertama yang memproses film $C$, reset gate, update gate, dan candidate hidden state diperoleh sebagai berikut (vektor ditampilkan dalam bentuk baris).

    $$
    \begin{aligned}
    \mathbf r_2^\top&\approx[0.570439,0.684876],\\
    \mathbf z_2^\top&\approx[0.678977,0.593857],\\
    \widehat{\mathbf h}_2^\top&\approx[0.342786,0.660507],\\
    \mathbf h_2^\top&\approx[0.302810,0.340489].
    \end{aligned}
    $$

    Dengan menggunakan parameter setelah pembaruan pertama, mini-batch kedua menghasilkan

    $$
    \mathbf C^{(2)}\approx\begin{bmatrix}0.302810&0.340489\\0.254088&0.068768\end{bmatrix},\qquad
    \mathbf O^{(2)}\approx\begin{bmatrix}0.248623&0.229503\\0.053547&0.150798\end{bmatrix}.
    $$

    Target pada mini-batch kedua adalah $(B,A)$ dan BPR loss adalah $0.664668$. Hasil ini kebetulan sama dengan hasil parameter awal karena pembaruan pertama hanya mengubah parameter yang tidak langsung digunakan oleh mini-batch kedua, sedangkan hidden state dibawa dari forward sebelumnya. Setelah pembaruan kedua, mini-batch ketiga hanya memiliki satu sesi aktif dengan target $C$.

    $$
    \begin{aligned}
    \mathbf C^{(3)}&\approx[0.381883,-0.066488],\\
    \mathbf O^{(3)}&\approx[0.209545],\\
    \mathbf M^{(3)}&=[0],\qquad n_1^{(3)}=0.
    \end{aligned}
    $$

    Hidden state tetap diperbarui, tetapi tidak ada kandidat negatif sehingga loss adalah `None` dan optimizer tidak melakukan pembaruan.

    | Mini-Batch | Sampel Valid | BPR Loss | Pembaruan Parameter |
    | :--------- | :----------- | :------- | :------------------ |
    | 1          | 2            | 0.593529 | Ya                  |
    | 2          | 2            | 0.664668 | Ya                  |
    | 3          | 0            | `None`   | Tidak               |

    $$
    \mathcal L_{\mathrm{epoch}}\approx\frac{2(0.593529)+2(0.664668)}{4}\approx\mathbf{0.629099}.
    $$

12. **`hiddenState_` dan `scores` (Sequential Computation dan Full Output Projection).** Untuk memperlihatkan evaluasi secara terpisah dari pelatihan, gunakan kembali seluruh parameter ilustratif awal sebelum pembaruan optimizer. Pada sesi $(A,C,B)$, input evaluasi adalah $(A,C)$ dan target adalah $(C,B)$.

    $$
    \mathbf H\approx\begin{bmatrix}0.218259&-0.127437\\0.302810&0.340489\end{bmatrix}.
    $$

    $$
    \begin{aligned}
    \mathbf O&=\mathbf H\mathbf W_o^\top+\mathbf 1_2\mathbf b_o^\top\\
    &\approx\begin{bmatrix}0.093642&-0.087380&0.155535&0.138145\\0.229503&0.248623&0.048977&0.486541\end{bmatrix}.
    \end{aligned}
    $$

    Berbeda dengan sampled output projection, setiap baris memiliki skor terhadap seluruh film $(A,B,C,D)$. Skor pada baris kedua hanya menggunakan riwayat $(A,C)$ dan belum menggunakan film $B$ sebagai input.

13. **`yScores`, `yRank`, `hits`, dan `rr` (Recall@K dan MRR@K).** Tetapkan $K=2$ dan gunakan parameter awal yang sama untuk seluruh sesi evaluasi.

    $$
    \mathbf p^{(1)}\approx\begin{bmatrix}0.155535\\0.248623\end{bmatrix}.
    $$

    Pada prediksi pertama, hanya skor film $C$ yang lebih besar atau sama dengan skor target. Pada prediksi kedua, film $B$ dan $D$ memiliki skor lebih besar atau sama dengan skor target film $B$.

    $$
    \mathbf\rho^{(1)}=[1,2],\qquad \mathbf a^{(1)}=[1,1],\qquad\mathbf r^{\mathrm{RR},(1)}=[1,0.5].
    $$

    Hasil evaluasi untuk seluruh pasangan input dan target pada dataset ilustratif adalah sebagai berikut.

    | Riwayat Input | Target | Skor Target | Peringkat | Hit@2 | Reciprocal Rank@2 |
    | :------------ | :----- | :---------- | :-------- | :---- | :---------------- |
    | $(A)$         | $C$    | 0.155535    | 1         | 1     | 1.0               |
    | $(A,C)$       | $B$    | 0.248623    | 2         | 1     | 0.5               |
    | $(B)$         | $D$    | 0.518128    | 1         | 1     | 1.0               |
    | $(D)$         | $A$    | 0.150798    | 2         | 1     | 0.5               |
    | $(D,A)$       | $C$    | 0.203257    | 2         | 1     | 0.5               |

    $$
    \begin{aligned}
    N&=(3-1)+(2-1)+(3-1)=5,\\
    \operatorname{Recall@2}&=\frac{1+1+1+1+1}{5}=\mathbf{1.0},\\
    \operatorname{MRR@2}&=\frac{1+0.5+1+0.5+0.5}{5}=\mathbf{0.7}.
    \end{aligned}
    $$

    Recall@2 mencapai nilai 1 karena seluruh target berada dalam dua peringkat teratas. MRR@2 bernilai 0.7 karena tidak seluruh target menempati peringkat pertama. Peningkatan margin skor tanpa perubahan peringkat dapat menurunkan BPR loss tanpa mengubah kedua metrik tersebut.

14. **`scoresFinal`, `itemIndices`, dan `itemScores` (Top-K Recommendation).** Untuk rekomendasi setelah riwayat $(A,C)$, gunakan baris skor terakhir dari perhitungan sequential dengan parameter awal.

    $$
    \mathbf o_2^\top\approx[0.229503,0.248623,0.048977,0.486541].
    $$

    Dengan `topk=2` dan `excludeSeen=False`, hasil rekomendasi adalah

    $$
    \mathcal I_{\mathrm{rec}}=(D,B),\qquad\mathbf o_{\mathrm{rec}}\approx[0.486541,0.248623].
    $$

    Jika `excludeSeen=True`, skor film $A$ dan $C$ digantikan dengan $-\infty$ sehingga

    $$
    \widetilde{\mathbf o}_2^\top\approx[-\infty,0.248623,-\infty,0.486541].
    $$

    Rekomendasi tetap $(D,B)$ karena kedua film tersebut belum terdapat pada riwayat input. Model tidak menggunakan softmax atau token masking tambahan untuk memprediksi item berikutnya.

Seluruh contoh numerik dihitung menggunakan parameter ilustratif dan diverifikasi melalui kelas GRU4Rec yang diberikan dengan PyTorch 2.10.0 pada CPU. Nilai contoh bukan hasil pelatihan pada MovieLens 100K dan tidak menunjukkan performa generalisasi model. Evaluasi pada langkah 12–14 menggunakan parameter awal, sedangkan langkah 10–11 menggunakan pembaruan optimizer yang sebenarnya.

---

## 5. Aplikasi Gated Recurrent Unit for Recommendation (GRU4Rec)

1. **Rekomendasi Film.** Memprediksi film berikutnya yang kemungkinan dipilih pengguna berdasarkan urutan film yang sebelumnya telah ditonton atau diberi rating.
2. **Rekomendasi Produk E-Commerce.** Mempelajari urutan klik atau pembelian produk selama sesi untuk memperkirakan produk berikutnya, termasuk pada sesi pengunjung tanpa profil pengguna jangka panjang.
3. **Rekomendasi Konten Digital.** Memperbarui representasi minat pengguna secara berurutan berdasarkan konsumsi musik, video, atau artikel untuk menghasilkan rekomendasi yang sesuai dengan konteks sesi.
4. **Pemeringkatan Kandidat Item.** Menggunakan hidden state yang telah diperbarui berdasarkan interaksi terakhir untuk menghitung skor kandidat. Item diurutkan berdasarkan skor tersebut untuk membentuk rekomendasi Top-K.

Pada implementasi ini, `histories` dibentuk dari **ID film yang diurutkan berdasarkan timestamp**. Timestamp digunakan untuk menentukan urutan interaksi, bukan sebagai fitur input model. Seluruh riwayat seorang pengguna diperlakukan sebagai satu sesi; pemisahan sesi berdasarkan jeda waktu, informasi genre, nilai rating, atau fitur kontekstual lainnya memerlukan preprocessing atau penyesuaian model.

---

## 6. Kelebihan dan Kekurangan Gated Recurrent Unit for Recommendation (GRU4Rec)

| Kelebihan (_Pros_)                                                                                                                                                                                                                                                            | Kekurangan (_Cons_)                                                                                                                                                                                                                                                                                                 |
| :---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | :------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| **Mempelajari Urutan dan Konteks Sesi.** GRU dapat membentuk representasi interaksi historis secara rekursif sehingga rekomendasi tidak hanya bergantung pada popularitas global atau item terakhir.                                                                          | **Komputasi Rekursif Antarposisi.** Hidden state pada suatu langkah bergantung pada langkah sebelumnya sehingga pemrosesan posisi dalam satu sesi tidak dapat diparalelkan sepenuhnya seperti pada arsitektur attention.                                                                                            |
| **Mengatur Informasi Historis Secara Adaptif.** Reset Gate dan Update Gate membantu model memilih informasi lama yang relevan dan mengendalikan pembaruan representasi, sekaligus menyediakan jalur propagasi gradien yang lebih baik daripada RNN sederhana.                 | **Keterbatasan Dependensi Jangka Panjang.** Seluruh riwayat dirangkum dalam hidden state berdimensi tetap. Informasi lama dapat berkurang atau terlupakan, dan pelatihan dengan truncation window pendek membatasi penugasan kredit temporal. Mekanisme gate tidak menghilangkan seluruh risiko vanishing gradient. |
| **Mendukung Rekomendasi Berbasis Sesi Tanpa Profil Pengguna.** Model dapat membentuk representasi dari urutan interaksi saat ini tanpa membutuhkan embedding ID pengguna eksplisit, sehingga sesuai untuk pengunjung yang belum teridentifikasi.                              | **Menghadapi Masalah Cold-Start dan Data Sparsity.** Sesi dengan sangat sedikit interaksi memberikan konteks terbatas. Item baru tanpa data interaksi tidak memiliki representasi terlatih yang memadai pada model berbasis ID.                                                                                     |
| **Memperbarui Representasi Secara Inkremental.** Setelah menerima interaksi baru, hidden state dapat diperbarui menggunakan satu langkah GRU tanpa menghitung ulang seluruh riwayat jika state sebelumnya dipertahankan. Hal ini mendukung rekomendasi online yang responsif. | **Pengelolaan Hidden State dan Batas Sesi.** Sistem perlu menjaga state setiap sesi serta meresetnya ketika sesi baru dimulai. Penentuan batas sesi atau konteks yang tidak tepat dapat mengurangi relevansi rekomendasi.                                                                                           |
| **Mendukung Sampling untuk Pelatihan Skala Besar.** Session-parallel mini-batches dan sampled output dapat mengurangi biaya perhitungan kandidat selama pelatihan, terutama ketika katalog item jauh lebih besar daripada jumlah kandidat yang disampling.                    | **Sensitif terhadap Strategi Sampling dan Fungsi Loss.** Distribusi kandidat negatif memengaruhi sinyal pembelajaran; kandidat yang sebenarnya relevan dapat dianggap negatif. Jumlah sampel, ranking objective, dan bias popularitas dapat memengaruhi kualitas rekomendasi.                                       |
| **Mengoptimalkan Pemeringkatan Item Berikutnya.** GRU4Rec dapat dilatih menggunakan ranking loss yang memperhatikan skor relatif item, sehingga sesuai dengan tujuan pemilihan rekomendasi Top-K.                                                                             | **Biaya Pemeringkatan Katalog dan Tuning Pelatihan.** Perhitungan skor terhadap seluruh katalog meningkat seiring jumlah item. Kualitas model dipengaruhi dimensi hidden state, regularisasi, learning rate, panjang sesi, dan konfigurasi loss. Keunggulan atas algoritma lain tidak dijamin pada setiap dataset.  |
