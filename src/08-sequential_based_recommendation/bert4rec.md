## Bidirectional Encoder Representations from Transformers for Sequential Recommendation (BERT4Rec)

**Bidirectional Encoder Representations from Transformers for Sequential Recommendation (BERT4Rec)** adalah model rekomendasi sekuensial yang menggunakan **Bidirectional Multi-Head Self-Attention** dan **Position-Wise Feed-Forward Network (PFFN)** untuk mempelajari pola interaksi pengguna. Berbeda dengan SASRec yang menggunakan causal mask, BERT4Rec memungkinkan setiap posisi memanfaatkan konteks dari interaksi sebelum dan sesudahnya dalam sekuens input. Selama pelatihan, sebagian item digantikan dengan token `[MASK]` dan model memprediksi kembali item aktual pada posisi tersebut melalui pendekatan **Cloze task**.

Pada implementasi `class BERT4Rec(nn.Module)`, kelas `BERT4RecDataset` membentuk sekuens input, indeks posisi masking, dan target aktual berdasarkan riwayat interaksi pengguna. Metode `forward()` menggantikan item pada posisi masking, menggabungkan **Item Embedding** dan **Positional Embedding**, kemudian memprosesnya melalui beberapa blok `BERT4RecBlock`. Representasi pada posisi masking diproyeksikan dan dikalikan dengan matriks item embedding yang digunakan bersama (_weight tying_) untuk menghasilkan logit prediksi. Fungsi `trainBERT4Rec()` menggunakan `nn.CrossEntropyLoss(ignore_index=-1)` selama pelatihan. Saat inferensi, token `[MASK]` ditempatkan setelah interaksi terakhir yang diketahui untuk memprediksi dan mengurutkan kandidat item berikutnya.

> **Catatan:** Penggunaan **GPU direkomendasikan** untuk mempercepat proses pelatihan BERT4Rec, khususnya ketika panjang sekuens, dimensi embedding, jumlah blok Transformer, jumlah item, atau jumlah data meningkat. Pelatihan tetap dapat dilakukan menggunakan **CPU**, tetapi biasanya membutuhkan waktu lebih lama. Jika komputer tidak memiliki GPU yang kompatibel, alternatifnya adalah menjalankan notebook melalui **Google Colab** atau **Kaggle Notebooks** dengan akselerator GPU, sesuai ketersediaan dan batas penggunaan masing-masing layanan.

---

## 1. Persamaan Model & Pemetaan Variabel Kode

Model BERT4Rec menggabungkan masking sekuens, embedding item, embedding posisi, Bidirectional Multi-Head Self-Attention, PFFN, dan layer prediksi menggunakan persamaan berikut.

$$
\begin{aligned}
\mathbf H_i^{(0)}
&=\operatorname{Dropout}(\widetilde{\mathbf E}_{S_i'^u}+\mathbf P_i)\\
\mathbf X^{(\ell)}&=\mathbf H^{(\ell-1)}\\
\mathbf Q_a^{(\ell)}&=\mathbf X^{(\ell)}\mathbf W_a^{Q,(\ell)}\\
\mathbf K_a^{(\ell)}&=\mathbf X^{(\ell)}\mathbf W_a^{K,(\ell)}\\
\mathbf V_a^{(\ell)}&=\mathbf X^{(\ell)}\mathbf W_a^{V,(\ell)}\\
\mathbf Z_a^{(\ell)}&=\frac{\mathbf Q_a^{(\ell)}(\mathbf K_a^{(\ell)})^\top}{\sqrt{d_h}}\\
\widehat{\mathbf Z}_a^{(\ell)}&=\mathbf Z_a^{(\ell)}+\mathbf C_{\mathrm{pad}}\\
\mathbf A_a^{(\ell)}&=\operatorname{softmax}(\widehat{\mathbf Z}_a^{(\ell)})\\
\mathbf S_a^{(\ell)}&=\operatorname{Dropout}(\mathbf A_a^{(\ell)})\mathbf V_a^{(\ell)}\\
\mathbf C^{(\ell)}&=\operatorname{Concat}(\mathbf S_1^{(\ell)},\ldots,\mathbf S_h^{(\ell)})\\
\mathbf{MH}^{(\ell)}&=\mathbf C^{(\ell)}\mathbf W^{O,(\ell)}\\
\mathbf R_1^{(\ell)}&=\mathbf X^{(\ell)}+\operatorname{Dropout}(\mathbf{MH}^{(\ell)})\\
\mathbf A^{0,(\ell)}&=\operatorname{LayerNorm}_1^{(\ell)}(\mathbf R_1^{(\ell)})\\
\mathbf U^{(\ell)}&=\mathbf A^{0,(\ell)}\mathbf W^{(1,\ell)}+\mathbf b^{(1,\ell)}\\
\mathbf G^{(\ell)}&=\operatorname{GELU}(\mathbf U^{(\ell)})\\
\mathbf F^{(\ell)}&=\mathbf G^{(\ell)}\mathbf W^{(2,\ell)}+\mathbf b^{(2,\ell)}\\
\mathbf R_2^{(\ell)}&=\mathbf A^{0,(\ell)}+\operatorname{Dropout}(\mathbf F^{(\ell)})\\
\mathbf H^{(\ell)}&=\operatorname{LayerNorm}_2^{(\ell)}(\mathbf R_2^{(\ell)})\\
\mathbf H^m&=\mathbf H^{(L)}[\mathbf M]\\
\mathbf U^P&=\mathbf H^m\mathbf W^P+\mathbf b^P\\
\mathbf G^P&=\operatorname{GELU}(\mathbf U^P)\\
\mathbf O&=\mathbf G^P\mathbf E^\top+\mathbf b^O\\
\mathbf P^O&=\operatorname{softmax}(\mathbf O).
\end{aligned}
$$

Indeks item dimulai dari 0 agar sesuai dengan pengindeksan PyTorch, sedangkan posisi sekuens pada persamaan dimulai dari 1. Setiap persamaan di atas berlaku untuk satu sekuens interaksi pengguna. Kode menghitung seluruh sekuens dalam satu _batch_ sekaligus.

Matriks bobot pada persamaan menggunakan konvensi perkalian vektor baris. PyTorch `nn.Linear` menyimpan bobot dalam orientasi transpose dari konvensi tersebut. Softmax pada attention diterapkan pada dimensi Key, sedangkan softmax pada layer prediksi diterapkan pada dimensi kandidat item.

Persamaan mengikuti arsitektur BERT4Rec pada [Sun et al. (2019), Bagian 3.2–3.6](https://arxiv.org/html/1904.06690#S3). Detail padding, inisialisasi, pengambilan sampel, dan optimasi pada pembahasan berikut disesuaikan dengan implementasi PyTorch dalam notebook ini, bukan reproduksi seluruh konfigurasi eksperimen pada paper asli.

### Notasi Umum: Pengguna, Item, dan Sekuens Interaksi

Untuk pengguna $u$, riwayat interaksi diurutkan secara kronologis berdasarkan timestamp. Dua interaksi terakhir dipisahkan sebagai target validasi dan pengujian.

$$
\begin{aligned}
\mathcal S^u&=(S_1^u,S_2^u,\ldots,S_J^u),\\
\mathcal S_{\mathrm{train}}^u&=(S_1^u,\ldots,S_{J-2}^u),\\
\mathcal S_{\mathrm{val}}^u&=(S_1^u,\ldots,S_{J-1}^u),\\
\mathcal S_{\mathrm{test}}^u&=\mathcal S^u.
\end{aligned}
$$

Pemisahan riwayat dilakukan sebelum inisialisasi `BERT4RecDataset`. Berbeda dengan SASRec, target validasi dan pengujian disertakan pada sekuens masing-masing karena item tersebut digantikan dengan token `[MASK]` sebelum memasuki Transformer.

Misalkan $\mathcal T^u=(T_1^u,\ldots,T_{J_s}^u)$ merupakan riwayat yang diberikan kepada dataset sesuai mode pelatihan, validasi, atau pengujian. Dataset mengambil maksimal $N$ interaksi terakhir.

$$
\begin{aligned}
t&=\min(J_s,N),\\
s_i&=T_{J_s-t+i}^u,\qquad 1\leq i\leq t,\\
\mathcal S_u&=(s_1,\ldots,s_t,\underbrace{p,\ldots,p}_{N-t}).
\end{aligned}
$$

Token khusus ditentukan berdasarkan jumlah item aktual.

$$
\mathcal V=\{0,1,\ldots,|\mathcal V|-1\},\qquad
m=|\mathcal V|,\qquad p=|\mathcal V|+1.
$$

| Simbol Matematis                  | Variabel dalam Kode                        | Penjelasan                                                                                                      |
| :-------------------------------- | :----------------------------------------- | :-------------------------------------------------------------------------------------------------------------- |
| $u,\ i$                         | `userId`, `movieId`                    | Indeks pengguna dan film; ID item dimulai dari 0, sedangkan ID pengguna digunakan untuk mengelompokkan riwayat. |
| $\mathcal V$                    | Seluruh ID item aktual                     | Kumpulan item yang dapat diprediksi oleh model.                                                                 |
| $\lvert\mathcal V\rvert$        | `numOfItems`, `numItems`               | Jumlah item aktual dalam katalog.                                                                               |
| $\mathcal S^u$                  | `history` dalam `histories`            | Riwayat lengkap interaksi pengguna.                                                                             |
| $S_j^u$                         | `history[j - 1]`                         | Item pada posisi ke-$j$ dalam riwayat lengkap.                                                                |
| $J$                             | `len(history)` sebelum pemisahan         | Jumlah seluruh interaksi pengguna.                                                                              |
| $\mathcal S_{\mathrm{train}}^u$ | `history[:-2]` dalam `historiesTrain`  | Riwayat tanpa target validasi dan pengujian.                                                                    |
| $\mathcal S_{\mathrm{val}}^u$   | `history[:-1]` dalam `historiesVal`    | Riwayat hingga target validasi.                                                                                 |
| $\mathcal S_{\mathrm{test}}^u$  | `history` dalam `histories`            | Riwayat hingga target pengujian.                                                                                |
| $\mathcal T^u,\ J_s$            | `history`, `len(history)` pada dataset | Riwayat yang diterima dataset setelah pemisahan.                                                                |
| $N$                             | `sequenceLengthInput`                    | Panjang sekuens setelah truncation dan padding.                                                                 |
| $t$                             | `validLength`                            | Jumlah item aktual setelah truncation, sebelum padding, dengan $1\leq t\leq N$.                               |
| $s_i$                           | `Su[i - 1]`                              | Item aktual pada posisi ke-$i$.                                                                               |
| $\mathcal S_u$                  | `Su`                                     | Sekuens input berukuran $(N,)$ setelah right-padding.                                                         |
| $m$                             | `self.maskTokenId`                       | Indeks token `[MASK]`.                                                                                        |
| $p$                             | `self.padId`                             | Indeks token `[PAD]`.                                                                                         |
| $B$                             | `batchSize`, `Su.size(0)`              | Jumlah sekuens dalam satu batch.                                                                                |

Pada pembahasan ini, $t$ menyatakan panjang aktual tanpa padding, sedangkan $N$ menyatakan panjang input yang diproses Transformer. Pada konfigurasi notebook, `sequenceLengthInput=sequenceLengthMax=20`. Secara umum, panjang input tidak boleh melebihi jumlah baris tabel positional embedding (`sequenceLengthMax`). Riwayat kosong tidak dimasukkan ke dataset.

Misalnya, dengan riwayat $(A,B,C,D,E,F,G)$ dan `sequenceLengthInput=4`, input pelatihan adalah $(B,C,D,E)$, input validasi adalah $(C,D,E,F)$, dan input pengujian adalah $(D,E,F,G)$. Pada validasi, $F$ dimasking sebagai target; pada pengujian, $G$ dimasking sebagai target.

### Notasi Masked Sequence (Cloze Task)

BERT4Rec memilih posisi item aktual secara acak tanpa pengembalian selama pelatihan. Jumlah posisi masking ditentukan berdasarkan proporsi masking dan panjang aktual sekuens.

$$
\begin{aligned}
k_{\max}&=\max(1,\operatorname{round}(\rho N)),\\
k&=\max(1,\operatorname{round}(\rho t)),\\
\mathcal M&\sim\operatorname{Uniform}
\left(\{A\subseteq\{1,\ldots,t\}:|A|=k\}\right).
\end{aligned}
$$

Kode mengambil urutan posisi $(m_1,\ldots,m_k)$ dari hasil permutasi acak. Untuk membentuk tensor berukuran tetap, posisi pertama diulang sebanyak $k_{\max}-k$ kali dan target tambahan diberi nilai $-1$.

$$
\begin{aligned}
\mathbf M&=(m_1,\ldots,m_k,\underbrace{m_1,\ldots,m_1}_{k_{\max}-k}),\\
\mathbf y&=(s_{m_1},\ldots,s_{m_k},\underbrace{-1,\ldots,-1}_{k_{\max}-k}),\\
S_i'^u&=\begin{cases}
m,&i\in\mathcal M,\\
s_i,&i\notin\mathcal M,\ 1\leq i\leq t,\\
p,&t<i\leq N.
\end{cases}
\end{aligned}
$$

Pada validasi dan pengujian, hanya posisi aktual terakhir yang dimasking.

$$
\mathbf M=(t),\qquad\mathbf y=(s_t).
$$

| Simbol Matematis         | Variabel dalam Kode                                  | Penjelasan                                                                                                           |
| :----------------------- | :--------------------------------------------------- | :------------------------------------------------------------------------------------------------------------------- |
| $\rho$                 | `self.maskProportions`                             | Proporsi item yang dipilih untuk masking.                                                                            |
| $k_{\max}$             | `self.numOfMask`                                   | Jumlah slot masking tetap selama pelatihan.                                                                          |
| $k$                    | `numOfMask` dalam `__getitem__()`                | Jumlah posisi masking aktual sebelum padding target.                                                                 |
| $\operatorname{round}$ | `round(...)`                                       | Pembulatan Python ke bilangan bulat terdekat; nilai tepat setengah dibulatkan ke bilangan genap.                     |
| $\mathcal M$           | Posisi unik dari `torch.randperm(...)[:numOfMask]` | Kumpulan posisi aktual yang dipilih secara acak.                                                                     |
| $m_j$                  | Elemen `M` sebelum padding, ditambah 1             | Posisi masking ke-$j$ pada notasi berbasis 1.                                                                      |
| $k_{\max}-k$           | `padCount`                                         | Jumlah slot tambahan untuk menyamakan ukuran batch.                                                                  |
| $\mathbf M$            | `M`                                                | Vektor posisi masking dengan indeks berbasis 0 dalam kode; panjang $k_{\max}$ saat pelatihan atau 1 saat evaluasi. |
| $\mathbf y$            | `y = Su[M]` sebelum padding, lalu `F.pad(...)`   | ID item aktual pada posisi masking dan target tambahan bernilai $-1$.                                              |
| $\mathcal S'_u$        | `SuMask`                                           | Sekuens setelah item pada posisi terpilih digantikan dengan token `[MASK]`.                                        |
| $S_i'^u$               | `SuMask[:, i - 1]`                                 | Item atau token khusus pada posisi ke-$i$ setelah masking.                                                         |

Misalnya, dengan `sequenceLengthInput=20`, `maskProportions=0.2`, dan `validLength=5`, diperoleh $k_{\max}=4$ dan $k=1$. Jika sekuens aktual adalah $(A,B,C,D,E)$ dan posisi kedua terpilih, kode menghasilkan `M=[1,1,1,1]` dan `y=[ID_B,-1,-1,-1]`. Pengulangan posisi tidak menambahkan item yang dimasking karena `scatter_()` menuliskan token yang sama. Target tambahan diabaikan ketika menghitung loss.

### Notasi Item Embedding dan Positional Embedding

BERT4Rec menggunakan item embedding untuk merepresentasikan karakteristik laten item dan token khusus, serta positional embedding untuk merepresentasikan urutan interaksi. Kedua embedding dijumlahkan, kemudian diproses menggunakan dropout.

$$
\begin{aligned}
\widetilde{\mathbf E}&\in\mathbb R^{(|\mathcal V|+2)\times d},\\
\mathbf P&\in\mathbb R^{N_{\max}\times d},\\
\mathbf H_i^{(0)}&=\operatorname{Dropout}(\widetilde{\mathbf E}_{S_i'^u}+\mathbf P_i),\qquad 1\leq i\leq N.
\end{aligned}
$$

| Simbol Matematis                   | Variabel dalam Kode                          | Penjelasan                                                                                      |
| :--------------------------------- | :------------------------------------------- | :---------------------------------------------------------------------------------------------- |
| $d$                              | `embedDim`                                 | Jumlah koordinat laten setiap item dan posisi.                                                  |
| $N_{\max}$                       | `sequenceLengthMax`                        | Jumlah posisi pada tabel positional embedding.                                                  |
| $\widetilde{\mathbf E}$          | `self.embedItems.weight`                   | Matriks embedding item aktual dan dua token khusus.                                             |
| $\widetilde{\mathbf E}_{S_i'^u}$ | `EItem[:, i - 1, :]`                       | Vektor embedding item atau token pada posisi $i$.                                             |
| $\widetilde{\mathbf E}_m$        | `self.embedItems.weight[self.maskTokenId]` | Embedding token `[MASK]` yang dipelajari.                                                     |
| $\widetilde{\mathbf E}_p$        | `self.embedItems.weight[self.padId]`       | Embedding token `[PAD]`, diinisialisasi nol dan tidak menerima gradien dari embedding lookup. |
| $\mathbf P$                      | `self.embedPos.weight`                     | Matriks positional embedding berukuran $(N_{\max},d)$.                                        |
| $\mathbf P_i$                    | `self.embedPos(torch.arange(...))`         | Vektor embedding posisi ke-$i$.                                                               |
| $i-1$                            | Elemen `torch.arange(Su.size(1), ...)`     | Indeks posisi berbasis 0 dari 0 hingga $N-1$.                                                 |
| $\operatorname{Dropout}$         | `self.dropout(...)`                        | Menonaktifkan elemen secara acak dan menskalakan elemen yang dipertahankan saat pelatihan.      |
| $\mathbf H^{(0)}$                | `H` sebelum `for block in self.blocks`   | Representasi awal berukuran $(N,d)$.                                                          |

Dengan `sequenceLengthInput=20` dan `embedDim=64`, satu sekuens menghasilkan representasi berukuran $(20,64)$. Positional embedding dimulai dari posisi pertama, sesuai dengan strategi right-padding. Meskipun item embedding pada posisi padding bernilai nol, positional embedding dapat membuat representasi posisi tersebut tidak nol. Attention mask mencegah posisi padding digunakan sebagai Key, sedangkan prediksi loss hanya menggunakan posisi masking aktual.

### Notasi Layer Normalization

Layer Normalization menormalisasi fitur laten pada setiap posisi sekuens secara independen. Pada BERT4Rec, normalisasi diterapkan setelah Residual Connection pada sublayer Multi-Head Self-Attention dan PFFN (_Post-LN_).

$$
\begin{aligned}
\mu_i&=\frac{1}{d}\sum_{f=1}^{d}x_{if},\\
\sigma_i^2&=\frac{1}{d}\sum_{f=1}^{d}(x_{if}-\mu_i)^2,\\
\operatorname{LayerNorm}(\mathbf x_i)
&=\boldsymbol\gamma\odot
\frac{\mathbf x_i-\mu_i}{\sqrt{\sigma_i^2+\epsilon}}
+\boldsymbol\beta.
\end{aligned}
$$

| Simbol Matematis             | Variabel dalam Kode                          | Penjelasan                                                      |
| :--------------------------- | :------------------------------------------- | :-------------------------------------------------------------- |
| $\mathbf x_i$              | `R1[:, i - 1, :]`, `R2[:, i - 1, :]`     | Vektor yang akan dinormalisasi pada posisi $i$.               |
| $x_{if},\ f$               | Elemen `R1` atau `R2`, indeks fitur      | Nilai koordinat laten ke-$f$ dan indeksnya.                   |
| $\mu_i$                    | Dihitung oleh `nn.LayerNorm`               | Rata-rata koordinat laten pada posisi $i$.                    |
| $\sigma_i^2$               | Dihitung oleh `nn.LayerNorm`               | Varians koordinat laten dengan pembagi $d$.                   |
| $\epsilon$                 | `normEps=1e-5`                             | Konstanta kecil untuk stabilitas numerik.                       |
| $\boldsymbol\gamma$        | `self.norm1.weight`, `self.norm2.weight` | Parameter skala yang dipelajari, diinisialisasi dengan nilai 1. |
| $\boldsymbol\beta$         | `self.norm1.bias`, `self.norm2.bias`     | Parameter bias yang dipelajari, diinisialisasi dengan nilai 0.  |
| $\odot$                    | Perkalian elemen                             | Perkalian hasil normalisasi dengan parameter skala.             |
| $\operatorname{LayerNorm}$ | `self.norm1(...)`, `self.norm2(...)`     | Normalisasi pada dimensi embedding.                             |

Layer Normalization mempertahankan ukuran representasi $(N,d)$ untuk setiap sekuens. Setiap blok `BERT4RecBlock` memiliki dua Layer Normalization dengan parameter yang dipelajari secara independen.

### Notasi Bidirectional Multi-Head Self-Attention

Multi-Head Self-Attention membentuk representasi Query, Key, dan Value, kemudian membagi dimensi representasi ke beberapa attention head. Setiap head menghitung relevansi antarposisi secara independen.

$$
\begin{aligned}
d_h&=\frac{d}{h},\\
\mathbf Q_a&=\mathbf X\mathbf W_a^Q,\\
\mathbf K_a&=\mathbf X\mathbf W_a^K,\\
\mathbf V_a&=\mathbf X\mathbf W_a^V,\\
\mathbf Z_a&=\frac{\mathbf Q_a\mathbf K_a^\top}{\sqrt{d_h}},\qquad 1\leq a\leq h.
\end{aligned}
$$

Padding mask diberikan oleh

$$
(C_{\mathrm{pad}})_{ij}=
\begin{cases}
0,&S_j'^u\neq p,\\
-\infty,&S_j'^u=p.
\end{cases}
$$

Skor attention setelah penerapan padding mask dinormalisasi menggunakan softmax. Dropout diterapkan pada bobot attention sebelum agregasi Value.

$$
\begin{aligned}
\widehat{\mathbf Z}_a&=\mathbf Z_a+\mathbf C_{\mathrm{pad}},\\
(A_a)_{ij}&=\frac{\exp((\widehat Z_a)_{ij})}{\sum_{r=1}^{N}\exp((\widehat Z_a)_{ir})},\\
\mathbf S_a&=\operatorname{Dropout}(\mathbf A_a)\mathbf V_a,\\
\mathbf C&=\operatorname{Concat}(\mathbf S_1,\ldots,\mathbf S_h),\\
\mathbf{MH}&=\mathbf C\mathbf W^O,\\
\mathbf R_1&=\mathbf X+\operatorname{Dropout}(\mathbf{MH}),\\
\mathbf A^0&=\operatorname{LayerNorm}_1(\mathbf R_1).
\end{aligned}
$$

| Simbol Matematis                              | Variabel dalam Kode                                    | Penjelasan                                                                                                         |
| :-------------------------------------------- | :----------------------------------------------------- | :----------------------------------------------------------------------------------------------------------------- |
| $\mathbf X$                                 | `X` pada `BERT4RecBlock.forward()`                 | Representasi dari embedding awal atau blok sebelumnya.                                                             |
| $h$                                         | `self.numOfAttentionHeads`                           | Jumlah attention head.                                                                                             |
| $a$                                         | Indeks attention head                                  | Nomor head dari 1 hingga $h$.                                                                                    |
| $d_h$                                       | `self.dimensionPerAttentionHead`                     | Dimensi representasi pada setiap head.                                                                             |
| $\mathbf W_a^Q,\mathbf W_a^K,\mathbf W_a^V$ | Bagian bobot `self.wq`, `self.wk`, `self.wv`     | Matriks proyeksi matematis per head berukuran $(d,d_h)$; kode menggabungkannya menjadi proyeksi penuh $(d,d)$. |
| $\mathbf Q_a$                               | `Q[:, a - 1]`                                        | Representasi Query berukuran $(N,d_h)$ per sampel.                                                               |
| $\mathbf K_a$                               | `K[:, a - 1]`                                        | Representasi Key untuk menghitung relevansi antarposisi.                                                           |
| $\mathbf V_a$                               | `V[:, a - 1]`                                        | Representasi Value yang diagregasi oleh attention.                                                                 |
| $\sqrt{d_h}$                                | Dihitung oleh `F.scaled_dot_product_attention`       | Faktor skala skor dot product setiap head.                                                                         |
| $\mathbf Z_a$                               | Dihitung di dalam `F.scaled_dot_product_attention`   | Matriks skor attention berukuran $(N,N)$ per head.                                                               |
| $i,j,r$                                     | Indeks posisi sekuens                                  | Posisi Query, posisi Key, dan indeks penjumlahan softmax.                                                          |
| $\mathbf C_{\mathrm{pad}}$                  | `attnMask` (ekuivalen boolean)                       | Mask untuk mencegah akses terhadap token padding sebagai Key.                                                      |
| $\widehat{\mathbf Z}_a$                     | Dihitung di dalam `F.scaled_dot_product_attention`   | Skor attention setelah penerapan padding mask.                                                                     |
| $\mathbf A_a$                               | Dihitung di dalam `F.scaled_dot_product_attention`   | Bobot attention dengan jumlah setiap baris sebesar 1 sebelum dropout.                                              |
| $\operatorname{Dropout}(\mathbf A_a)$       | `dropout_p=self.dropout.p if self.training else 0.0` | Dropout pada bobot attention; dinonaktifkan saat evaluasi.                                                         |
| $\mathbf S_a$                               | `S[:, a - 1]`                                        | Hasil agregasi Value berukuran $(N,d_h)$ per head.                                                               |
| $\mathbf C$                                 | `C = S.transpose(1, 2).reshape(...)`                 | Gabungan output semua head berukuran $(N,d)$.                                                                    |
| $\mathbf W^O$                               | `self.wo.weight`                                     | Bobot proyeksi output berukuran $(d,d)$ dengan orientasi transpose terhadap persamaan.                           |
| $\mathbf{MH}$                               | `MH = self.wo(C)`                                    | Output Multi-Head Self-Attention.                                                                                  |
| $\mathbf R_1$                               | `R1 = X + self.dropout(MH)`                          | Hasil Residual Connection pertama.                                                                                 |
| $\mathbf A^0$                               | `A0 = self.norm1(R1)`                                | Representasi setelah Layer Normalization pertama.                                                                  |

Dengan `embedDim=64` dan `numOfAttentionHeads=2`, setiap head memiliki dimensi $d_h=32$. Tensor `Q`, `K`, dan `V` berukuran $(B,2,20,32)$ apabila panjang input 20. `attnMask` memiliki ukuran $(B,1,1,20)$ dan dapat di-_broadcast_ ke ukuran skor attention $(B,2,20,20)$.

Berbeda dengan causal mask pada SASRec, padding mask tidak membatasi akses berdasarkan urutan waktu. Setiap posisi dapat memperhatikan posisi valid sebelum maupun sesudahnya, termasuk token `[MASK]`, tetapi tidak dapat memperhatikan token `[PAD]` sebagai Key. Identitas item aktual pada posisi masking tidak diberikan melalui input pada posisi tersebut. Saat memprediksi item berikutnya, tidak ada interaksi masa depan yang diberikan kepada model.

### Notasi Position-Wise Feed-Forward Network (PFFN)

PFFN memproses representasi setiap posisi secara independen melalui dua layer linear dan fungsi aktivasi GELU. Dimensi representasi diperluas menjadi $4d$, kemudian dikembalikan menjadi $d$.

$$
\begin{aligned}
\mathbf U&=\mathbf A^0\mathbf W^{(1)}+\mathbf b^{(1)},\\
\mathbf G&=\operatorname{GELU}(\mathbf U),\\
\operatorname{GELU}(z)&=z\Phi(z)=\frac{z}{2}\left(1+\operatorname{erf}\left(\frac{z}{\sqrt2}\right)\right),\\
\mathbf F&=\mathbf G\mathbf W^{(2)}+\mathbf b^{(2)},\\
\operatorname{PFFN}(\mathbf A^0)&=\mathbf F,\\
\mathbf R_2&=\mathbf A^0+\operatorname{Dropout}(\mathbf F),\\
\mathbf H&=\operatorname{LayerNorm}_2(\mathbf R_2).
\end{aligned}
$$

| Simbol Matematis                      | Variabel dalam Kode                       | Penjelasan                                                                                 |
| :------------------------------------ | :---------------------------------------- | :----------------------------------------------------------------------------------------- |
| $\mathbf A^0$                       | `A0`                                    | Representasi setelah Self-Attention, Residual Connection, dan Layer Normalization pertama. |
| $4d$                                | `self.hiddenDim`                        | Dimensi hidden layer PFFN.                                                                 |
| $\mathbf W^{(1)},\ \mathbf b^{(1)}$ | `self.lin1.weight`, `self.lin1.bias`  | Bobot matematis berukuran $(d,4d)$ dan bias $(4d,)$.                                   |
| $\mathbf U$                         | `self.lin1(A0)`                         | Representasi hasil proyeksi pertama berukuran $(N,4d)$.                                  |
| $z$                                 | Elemen hasil proyeksi                     | Nilai skalar yang diproses oleh GELU.                                                      |
| $\Phi(z)$                           | Dihitung oleh `nn.GELU()`               | Fungsi distribusi kumulatif normal standar.                                                |
| $\operatorname{erf}$                | Dihitung secara internal                  | Error function yang digunakan dalam formulasi GELU eksak.                                  |
| $\mathbf G$                         | `pffnHidden = self.gelu(self.lin1(A0))` | Representasi hidden setelah GELU berukuran $(N,4d)$.                                     |
| $\mathbf W^{(2)},\ \mathbf b^{(2)}$ | `self.lin2.weight`, `self.lin2.bias`  | Bobot matematis berukuran $(4d,d)$ dan bias $(d,)$.                                    |
| $\mathbf F$                         | `pffn = self.lin2(pffnHidden)`          | Output PFFN berukuran $(N,d)$.                                                           |
| $\operatorname{PFFN}$               | `self.lin2(self.gelu(self.lin1(A0)))`   | Jaringan yang mempelajari hubungan nonlinier antarfitur laten pada setiap posisi.          |
| $\mathbf R_2$                       | `R2 = A0 + self.dropout(pffn)`          | Hasil Residual Connection kedua.                                                           |
| $\mathbf H$                         | `output = self.norm2(R2)`               | Output akhir blok Transformer.                                                             |

Dengan `embedDim=64`, PFFN menggunakan urutan dimensi $64\rightarrow256\rightarrow64$. Dimensi output dipertahankan agar dapat dijumlahkan dengan $\mathbf A^0$ melalui Residual Connection. Parameter PFFN digunakan bersama pada seluruh posisi dalam blok yang sama, tetapi berbeda antarblok.

### Notasi Transformer Blocks

BERT4Rec dapat menggunakan beberapa blok Transformer secara bertingkat. Output setiap blok menjadi input bagi blok berikutnya.

$$
\begin{aligned}
\mathbf H^{(0)}&=\operatorname{Dropout}(\widetilde{\mathbf E}(\mathcal S'_u)+\mathbf P_{1:N}),\\
\mathbf H^{(\ell)}&=\operatorname{BERT4RecBlock}^{(\ell)}(\mathbf H^{(\ell-1)},\mathbf C_{\mathrm{pad}}),
\qquad 1\leq\ell\leq L.
\end{aligned}
$$

| Simbol Matematis                          | Variabel dalam Kode                    | Penjelasan                                               |
| :---------------------------------------- | :------------------------------------- | :------------------------------------------------------- |
| $\ell$                                  | Posisi `block` dalam `self.blocks` | Nomor blok Transformer yang diproses.                    |
| $L$                                     | `numOfTransformerBlocks`             | Jumlah seluruh blok Transformer.                         |
| $\mathbf H^{(0)}$                       | `H` sebelum perulangan               | Representasi awal sebelum blok pertama.                  |
| $\mathbf P_{1:N}$                       | `self.embedPos(torch.arange(...))`   | Positional embedding untuk seluruh posisi input.         |
| $\mathbf H^{(\ell-1)}$                  | `H` sebelum `block(H, ...)`        | Representasi hasil blok sebelumnya.                      |
| $\operatorname{BERT4RecBlock}^{(\ell)}$ | `self.blocks[ell - 1]`               | Blok Transformer dengan parameter independen.            |
| $\mathbf C_{\mathrm{pad}}$              | `attnMask`                           | Padding mask yang digunakan pada seluruh blok.           |
| $\mathbf H^{(\ell)}$                    | `H = block(H, attnMask=attnMask)`    | Representasi kontekstual hasil blok ke-$\ell$.         |
| $\mathbf H^{(L)}$                       | `H` setelah perulangan               | Representasi kontekstual dari blok Transformer terakhir. |

Dengan `numOfTransformerBlocks=2`, model memproses representasi melalui urutan $\mathbf H^{(0)}\rightarrow\mathbf H^{(1)}\rightarrow\mathbf H^{(2)}$. Setiap blok mempertahankan ukuran representasi $(N,d)$ per sekuens.

### Notasi Bidirectional Encoder Representations from Transformers for Sequential Recommendation (BERT4Rec)

Representasi kontekstual pada posisi masking diambil dari output blok terakhir. Representasi tersebut diproyeksikan melalui layer linear dan GELU, kemudian dikalikan dengan transpose matriks embedding seluruh item aktual.

$$
\begin{aligned}
\mathbf H^m&=\mathbf H^{(L)}[\mathbf M],\\
\mathbf U^P&=\mathbf H^m\mathbf W^P+\mathbf b^P,\\
\mathbf G^P&=\operatorname{GELU}(\mathbf U^P),\\
\mathbf E&=\widetilde{\mathbf E}_{0:|\mathcal V|},\\
\mathbf O&=\mathbf G^P\mathbf E^\top+\mathbf b^O,\\
P^O_{ji}&=\frac{\exp(O_{ji})}{\sum_{v\in\mathcal V}\exp(O_{jv})}.
\end{aligned}
$$

Notasi irisan $0:|\mathcal V|$ menggunakan indeks item berbasis 0 dengan batas akhir eksklusif. Misalkan $k_s$ adalah jumlah slot masking pada setiap sampel, yaitu $k_{\max}$ selama pelatihan atau 1 selama validasi dan pengujian.

| Simbol Matematis              | Variabel dalam Kode                                              | Penjelasan                                                                                                           |
| :---------------------------- | :--------------------------------------------------------------- | :------------------------------------------------------------------------------------------------------------------- |
| $\mathbf H^{(L)}$           | `H`                                                            | Output blok Transformer terakhir.                                                                                    |
| $\mathbf M$                 | `M`                                                            | Vektor indeks posisi yang representasinya akan diambil.                                                              |
| $k_s$                       | `M.size(1)`                                                    | Jumlah slot masking, termasuk posisi tambahan saat pelatihan.                                                        |
| $\mathbf H^m$               | `HM = torch.gather(...)`                                       | Representasi kontekstual pada posisi masking berukuran $(k_s,d)$.                                                  |
| $\mathbf W^P,\ \mathbf b^P$ | `self.lin.weight`, `self.lin.bias`                           | Bobot dan bias proyeksi prediksi.                                                                                    |
| $\mathbf U^P$               | `self.lin(HM)`                                                 | Representasi setelah proyeksi linear.                                                                                |
| $\mathbf G^P$               | `HP = self.gelu(self.lin(HM))`                                 | Representasi prediksi setelah GELU.                                                                                  |
| $\mathbf E$                 | `EItemShared = self.embedItems.weight[:self.maskTokenId]`      | Matriks embedding item aktual berukuran $(\lvert\mathcal V\rvert,d)$ yang digunakan bersama oleh input dan output. |
| $\mathbf E^\top$            | `EItemShared.T`                                                | Transpose matriks embedding berukuran $(d,\lvert\mathcal V\rvert)$.                                                |
| $\mathbf b^O$               | `self.outputBias`                                              | Vektor bias prediksi setiap item aktual.                                                                             |
| $\mathbf O$                 | `output = HP @ EItemShared.T + self.outputBias`                | Matriks logit prediksi berukuran $(k_s,\lvert\mathcal V\rvert)$ per sekuens.                                       |
| $j$                         | Indeks slot masking                                              | Posisi baris prediksi yang berkorespondensi dengan target `y`.                                                     |
| $i,v$                       | Indeks kandidat item                                             | Item yang diberi skor dan indeks penjumlahan softmax.                                                                |
| $P^O_{ji}$                  | `torch.softmax(output, dim=-1)` pada slot $j$ dan item $i$ | Probabilitas kandidat item pada satu posisi masking.                                                                 |

Dengan `sequenceLengthInput=20`, `maskProportions=0.2`, dan `embedDim=64`, model menghasilkan **4 slot prediksi** saat pelatihan dan **1 slot prediksi** saat validasi atau pengujian. Setiap slot memiliki skor terhadap seluruh $|\mathcal V|$ item aktual. Token `[MASK]` dan `[PAD]` tidak termasuk kandidat prediksi.

Metode `forward()` mengembalikan logit, bukan probabilitas. Softmax tidak perlu diterapkan sebelum `nn.CrossEntropyLoss()` karena fungsi tersebut sudah mencakup LogSoftmax dan Negative Log-Likelihood Loss. Saat pemeringkatan, logit dapat digunakan langsung karena softmax mempertahankan urutan skor.

---

## 2. Cara Kerja Metode `forward(self, X)`

Sebelum `forward()` dipanggil, `BERT4RecDataset` membentuk tensor sekuens item dan indeks posisi masking bertipe `torch.long`, serta target aktual bertipe `torch.long`. Setiap sekuens dipotong hingga panjang maksimum input dan ditambahkan padding pada bagian kanan jika diperlukan. `DataLoader` menggabungkan sampel menjadi `Su` berukuran `(batchSize, sequenceLengthInput)`, serta `M` dan `y` berukuran `(batchSize, numOfMask)` saat pelatihan atau `(batchSize, 1)` saat validasi dan pengujian.

Alur komputasi di dalam `BERT4Rec.forward(X)` mengikuti urutan berikut.

1. **`Su` dan `M`** diambil dari tuple input `X`. `Su` memuat sekuens interaksi, sedangkan `M` menentukan posisi yang akan dimasking. Target `y` tidak diberikan kepada model.
2. **`SuMask`** menyalin `Su` melalui `Su.clone()`, kemudian menggunakan `SuMask.scatter_(1, M, self.maskTokenId)` untuk mengganti item terpilih dengan token `[MASK]` tanpa mengubah sekuens asli.
3. **`attnMask`** mengidentifikasi posisi yang bukan token `[PAD]` melalui `(SuMask != self.padId).unsqueeze(1).unsqueeze(1)`. Hasilnya berukuran `(batchSize, 1, 1, sequenceLengthInput)`.
4. **`EItem` dan `H`** mengambil item embedding dari `self.embedItems(SuMask)`, menjumlahkannya dengan positional embedding berdasarkan indeks yang dibentuk menggunakan `torch.arange()`, kemudian menerapkan dropout. Hasil `H` berukuran `(batchSize, sequenceLengthInput, embedDim)`.
5. **`self.blocks`** memproses representasi `H` melalui seluruh blok `BERT4RecBlock` secara berurutan menggunakan padding attention mask yang sama.
6. **`HM`** mengambil representasi pada setiap posisi masking melalui `torch.gather(H, dim=1, index=M.unsqueeze(-1).expand(-1, -1, H.size(-1)))`. Hasilnya berukuran `(batchSize, numOfMask, embedDim)`, dengan satu slot saat evaluasi.
7. **`HP`** memproses `HM` melalui `self.lin` dan `self.gelu` untuk menghasilkan representasi prediksi pada setiap posisi masking.
8. **`EItemShared`** mengambil embedding seluruh item aktual dari `self.embedItems.weight[:self.maskTokenId]` tanpa menyertakan token `[MASK]` dan `[PAD]`.
9. **`output`** menghitung logit menggunakan `HP @ EItemShared.T + self.outputBias`. Hasilnya berukuran `(batchSize, numOfMask, numOfItems)` saat pelatihan atau `(batchSize, 1, numOfItems)` saat evaluasi.
10. **`return output`** mengembalikan logit prediksi item tanpa menerapkan softmax.

Setiap blok `BERT4RecBlock.forward(X, attnMask)` melakukan komputasi berikut.

1. **`batch` dan `sequenceLength`** mengambil jumlah sampel dan panjang sekuens dari `X.shape`.
2. **`Q`, `K`, dan `V`** memproyeksikan `X` melalui tiga layer linear tanpa bias. Hasil setiap proyeksi diubah dari `(batchSize, sequenceLength, embedDim)` menjadi `(batchSize, numOfAttentionHeads, sequenceLength, dimensionPerAttentionHead)` melalui `reshape()` dan `transpose(2, 1)`.
3. **`S`** menggunakan `F.scaled_dot_product_attention(Q, K, V, attn_mask=attnMask, dropout_p=...)` untuk menghitung scaled dot-product, menerapkan padding mask, menormalisasi skor menggunakan softmax, menerapkan dropout pada bobot attention selama pelatihan, dan mengagregasi Value. Tidak digunakan causal mask.
4. **`C` dan `MH`** menggabungkan representasi seluruh attention head melalui `S.transpose(1, 2).reshape(...)`, kemudian memproyeksikan hasilnya melalui `self.wo` menjadi representasi berukuran `(batchSize, sequenceLength, embedDim)`.
5. **`R1` dan `A0`** menambahkan output attention setelah dropout pada input awal, kemudian menerapkan `self.norm1(R1)` untuk menormalisasi representasi pada dimensi embedding.
6. **`pffnHidden`** memproyeksikan `A0` melalui `self.lin1` dan menerapkan GELU. Hasilnya berukuran `(batchSize, sequenceLength, 4 * embedDim)`.
7. **`pffn`** menggunakan `self.lin2(pffnHidden)` untuk memproyeksikan kembali representasi ke dimensi embedding.
8. **`R2` dan `output`** menambahkan hasil PFFN setelah dropout pada `A0`, kemudian menerapkan `self.norm2(R2)` untuk menghasilkan representasi kontekstual akhir dari satu blok Transformer.

Konfigurasi `embedDim=64`, `numOfAttentionHeads=2`, `numOfTransformerBlocks=2`, dan `sequenceLengthInput=20` menghasilkan representasi berukuran $(B,20,64)$ pada setiap blok. Dengan `batchSize=128` dan `maskProportions=0.2`, bentuk tensor pada batch penuh adalah sebagai berikut.

| Variabel dalam Kode           | Pelatihan                          | Validasi dan Pengujian             |
| :---------------------------- | :--------------------------------- | :--------------------------------- |
| `Su`, `SuMask`            | $(128,20)$                       | $(128,20)$                       |
| `M`, `y`                  | $(128,4)$                        | $(128,1)$                        |
| `attnMask`                  | $(128,1,1,20)$                   | $(128,1,1,20)$                   |
| `EItem`, `H`              | $(128,20,64)$                    | $(128,20,64)$                    |
| `Q`, `K`, `V`, `S`    | $(128,2,20,32)$                  | $(128,2,20,32)$                  |
| `C`, `MH`, `R1`, `A0` | $(128,20,64)$                    | $(128,20,64)$                    |
| `pffnHidden`                | $(128,20,256)$                   | $(128,20,256)$                   |
| `pffn`, `R2`, output blok | $(128,20,64)$                    | $(128,20,64)$                    |
| `HM`, `HP`                | $(128,4,64)$                     | $(128,1,64)$                     |
| `EItemShared`               | $(\lvert\mathcal V\rvert,64)$    | $(\lvert\mathcal V\rvert,64)$    |
| `output`                    | $(128,4,\lvert\mathcal V\rvert)$ | $(128,1,\lvert\mathcal V\rvert)$ |

Jumlah sampel pada batch terakhir dapat kurang dari 128. Walaupun jumlah posisi masking aktual berbeda antar pengguna, pengulangan indeks `M` dan padding target `y` memastikan jumlah slot prediksi tetap sama pada satu batch pelatihan.

---

## 3. Proses Pelatihan dengan Adam, Cross-Entropy, dan Early Stopping

Fungsi `trainBERT4Rec(model, trainLoader, valLoader)` melatih model dengan **Adam**, learning rate awal `lr=1e-3`, parameter `betas=(0.9, 0.999)`, dan maksimum `epochs=20` secara default. Item embedding digunakan bersama oleh input model dan layer prediksi sehingga gradien dari kedua jalur berkontribusi pada pembaruan `model.embedItems.weight`.

### Pembentukan Posisi Masking dan Target Aktual

Selama pelatihan, `BERT4RecDataset` memilih posisi masking dari sekuens interaksi yang telah dipisahkan dari target validasi dan pengujian. Berbeda dengan SASRec, BERT4Rec pada implementasi ini tidak membentuk pasangan target positif dan negatif melalui negative sampling. Setiap posisi masking memiliki satu target aktual yang diprediksi terhadap seluruh kandidat item.

$$
\begin{aligned}
k_{\max}&=\max(1,\operatorname{round}(\rho N)),\\
k&=\max(1,\operatorname{round}(\rho t)),\\
\mathcal M&\sim\operatorname{Uniform}(\{A\subseteq\{1,\ldots,t\}:|A|=k\}),\\
y_j&=s_{m_j},\qquad 1\leq j\leq k.
\end{aligned}
$$

| Simbol Matematis | Variabel dalam Kode                    | Penjelasan                                                   |
| :--------------- | :------------------------------------- | :----------------------------------------------------------- |
| $\rho$         | `self.maskProportions`               | Proporsi posisi aktual yang dipilih untuk masking.           |
| $N$            | `sequenceLengthInput`                | Panjang tetap sekuens input.                                 |
| $t$            | `validLength`                        | Jumlah posisi aktual sebelum padding.                        |
| $k_{\max}$     | `self.numOfMask`                     | Jumlah slot masking tetap pada mode pelatihan.               |
| $k$            | `numOfMask`                          | Jumlah posisi aktual yang dipilih untuk masking.             |
| $\mathcal M$   | Posisi unik dari `M` sebelum padding | Kumpulan posisi yang diambil secara acak tanpa pengembalian. |
| $m_j$          | `M[j - 1] + 1` sebelum padding       | Posisi masking ke-$j$ dalam notasi berbasis 1.             |
| $y_j$          | `y[j - 1]`                           | Indeks item aktual yang menjadi target prediksi.             |
| $-1$           | Nilai padding pada `y`               | Penanda slot tambahan yang diabaikan pada perhitungan loss.  |

- **Target Aktual** diperoleh dari item yang benar-benar terdapat pada posisi masking sebelum penggantian token `[MASK]`.
- **Kandidat Item** mencakup seluruh item aktual dalam katalog, tetapi tidak mencakup token `[MASK]` dan `[PAD]`. Tidak dilakukan negative sampling karena probabilitas dihitung atas seluruh kelas item.
- **Dynamic Masking** dilakukan pada `BERT4RecDataset.__getitem__()` sehingga posisi masking dapat berubah setiap kali sampel pelatihan diakses.
- **Target Padding** bernilai $-1$ digunakan untuk menyamakan jumlah slot target, bukan sebagai ID item atau kelas prediksi.

Generator `torch.Generator().manual_seed(seed)` membuat urutan pengambilan sampel dapat direproduksi selama urutan pemanggilan dan konfigurasi generator sama. Generator tidak diatur ulang pada setiap pemanggilan `__getitem__()`, sehingga pola masking dapat berubah antar-epoch. Pada konfigurasi DataLoader saat ini (`num_workers=0`), satu generator dataset digunakan secara berurutan. Apabila menggunakan beberapa worker, generator perlu diatur agar masing-masing worker tidak menggunakan aliran acak yang identik. Pengacakan urutan sampel melalui `shuffle=True` tidak mengubah urutan item di dalam riwayat pengguna.

Pada implementasi ini, setiap ID film dalam riwayat diperlakukan sebagai interaksi. Nilai rating tidak diberikan kepada model sebagai fitur maupun target regresi; target merupakan identitas item. Jika riwayat dibentuk dari seluruh rating MovieLens 100K tanpa penyaringan rating, seluruh interaksi tersebut diperlakukan sebagai feedback implisit. Kondisi ini bergantung pada preprocessing dataset sebelum pembentukan `histories`.

### Tujuan Pelatihan (Fungsi _Loss_)

Untuk satu posisi masking $j$, model memprediksi distribusi probabilitas seluruh item aktual berdasarkan logit $\mathbf O_j$. Loss untuk target aktual $y_j$ adalah negative log-likelihood berikut.

$$
\begin{aligned}
P^O_{ji}&=\frac{\exp(O_{ji})}{\sum_{v\in\mathcal V}\exp(O_{jv})},\\
\ell_j&=-\log P^O_{j,y_j}\\
&=-O_{j,y_j}+\log\left(\sum_{v\in\mathcal V}\exp(O_{jv})\right).
\end{aligned}
$$

Untuk satu _batch_ berisi $B$ sekuens dengan $k_s$ slot masking per sekuens, hanya target dengan nilai selain $-1$ yang digunakan. Misalkan $\mathcal D$ merupakan kumpulan indeks target yang valid.

$$
\begin{aligned}
\mathcal D&=\{(q,j):1\leq q\leq B,\ 1\leq j\leq k_s,\ y_{qj}\neq-1\},\\
N_{\mathrm{valid}}&=|\mathcal D|,\\
\mathcal L_{\mathrm{Cloze}}&=-\frac{1}{N_{\mathrm{valid}}}
\sum_{(q,j)\in\mathcal D}\log P^O_{qj,y_{qj}}.
\end{aligned}
$$

| Simbol Matematis                | Variabel dalam Kode                                    | Penjelasan                                                     |
| :------------------------------ | :----------------------------------------------------- | :------------------------------------------------------------- |
| $q$                           | Indeks sampel dalam batch                              | Posisi sekuens pengguna dalam satu batch.                      |
| $B$                           | `Su.size(0)`                                         | Jumlah sekuens dalam batch.                                    |
| $k_s$                         | `M.size(1)`                                          | Jumlah slot masking dalam setiap sampel.                       |
| $j$                           | Indeks slot masking                                    | Posisi prediksi yang berkorespondensi dengan target.           |
| $i,v$                         | Indeks item aktual                                     | Kandidat item yang diberi skor dan indeks penjumlahan softmax. |
| $O_{qji}$                     | `yPred[q - 1, j - 1, i]`                             | Logit prediksi item $i$ pada slot $j$ untuk sampel $q$.  |
| $P^O_{qji}$                   | Softmax dari `yPred` pada dimensi terakhir           | Probabilitas prediksi item $i$ pada slot masking.            |
| $y_{qj}$                      | `y[q - 1, j - 1]`                                    | ID item aktual atau nilai padding $-1$.                      |
| $\mathcal D$                  | `y != -1`                                            | Mask boolean yang menandai target valid.                       |
| $N_{\mathrm{valid}}$          | `numValidTargets = (y != -1).count_nonzero().item()` | Jumlah target valid dalam batch.                               |
| $\ell_j$                      | Cross-entropy untuk satu target                        | Negative log-likelihood item aktual pada satu posisi masking.  |
| $\mathcal L_{\mathrm{Cloze}}$ | `loss = criterion(...)`                              | Rata-rata cross-entropy seluruh target valid.                  |

- **`CrossEntropyLoss(ignore_index=-1)`** menghitung LogSoftmax dan Negative Log-Likelihood Loss secara numerik stabil langsung dari logit dan mengabaikan target padding.
- **`yPred.flatten(0, 1)`** menggabungkan dimensi batch dan slot masking sehingga logit berukuran $(Bk_s,|\mathcal V|)$.
- **`y.flatten(0, 1)`** menggabungkan dimensi batch dan slot target menjadi vektor indeks kelas berukuran $(Bk_s,)$.

Misalnya, jika satu batch terdiri dari dua pengguna dengan masing-masing empat slot masking, tetapi hanya terdapat tiga dan dua target aktual, jumlah target valid adalah $N_{\mathrm{valid}}=5$, bukan 8. Tiga slot tambahan tidak berkontribusi pada loss maupun gradien dari keluaran pada slot tersebut.

### Inisialisasi Parameter Model

Sebelum pelatihan, `BERT4Rec` menginisialisasi bobot Linear dan Embedding layer menggunakan distribusi normal terpotong (_truncated normal distribution_).

$$
\begin{aligned}
W&\sim\operatorname{TruncatedNormal}(\mu=0,\sigma=0.02,a=-0.04,b=0.04),\\
\mathbf b_{\mathrm{linear}}&=\mathbf 0,\\
\widetilde{\mathbf E}_p&=\mathbf 0,\\
\mathbf b^O&=\mathbf 0,\\
\boldsymbol\gamma_{\mathrm{LN}}&=\mathbf 1,\qquad\boldsymbol\beta_{\mathrm{LN}}=\mathbf 0.
\end{aligned}
$$

| Simbol Matematis                                                   | Variabel dalam Kode                                                                    | Penjelasan                                                                                  |
| :----------------------------------------------------------------- | :------------------------------------------------------------------------------------- | :------------------------------------------------------------------------------------------ |
| $W$                                                              | `module.weight` pada `nn.Linear` dan `nn.Embedding`                              | Elemen bobot yang diinisialisasi menggunakan truncated normal.                              |
| $\mu$                                                            | `mean=0.0`                                                                           | Rata-rata distribusi normal sebelum truncation.                                             |
| $\sigma$                                                         | `std=0.02`                                                                           | Standar deviasi distribusi normal sebelum truncation.                                       |
| $a,b$                                                            | `a=-0.04`, `b=0.04`                                                                | Batas bawah dan atas distribusi, masing-masing berjarak dua standar deviasi dari rata-rata. |
| $\mathbf b_{\mathrm{linear}}$                                    | `module.bias`                                                                        | Bias Linear layer apabila tersedia, diinisialisasi nol.                                     |
| $\widetilde{\mathbf E}_p$                                        | `module.weight[module.padding_idx]`                                                  | Embedding padding yang dikembalikan menjadi nol setelah inisialisasi bobot.                 |
| $\mathbf b^O$                                                    | `self.outputBias`                                                                    | Bias output yang diinisialisasi secara eksplisit dengan nol.                                |
| $\boldsymbol\gamma_{\mathrm{LN}},\boldsymbol\beta_{\mathrm{LN}}$ | `self.norm1.weight`, `self.norm1.bias`, `self.norm2.weight`, `self.norm2.bias` | Parameter Layer Normalization yang mempertahankan inisialisasi default PyTorch.             |

Fungsi `self.apply(self.initWeights)` menerapkan inisialisasi secara rekursif pada seluruh submodule yang terdaftar, termasuk Linear layer di dalam setiap `BERT4RecBlock`. Dengan demikian, tidak diperlukan inisialisasi tambahan di dalam masing-masing blok. Parameter `self.outputBias` diinisialisasi langsung melalui `torch.zeros(numOfItems)` karena merupakan `nn.Parameter`, bukan submodule Linear atau Embedding.

Pada fungsi `trainBERT4Rec()` ini, regularisasi L2 dan weight decay tidak ditambahkan secara eksplisit. Dropout merupakan mekanisme regularisasi yang digunakan oleh arsitektur, sedangkan early stopping membatasi pelatihan berdasarkan validation loss. Learning rate tetap selama pelatihan karena tidak terdapat scheduler. Konfigurasi ini merupakan pilihan implementasi notebook, bukan pernyataan bahwa seluruh implementasi BERT4Rec menggunakan pengaturan yang sama.

### Langkah Pembaruan Parameter (Per Satu Batch)

1. **`model.train(training)`** mengaktifkan mode pelatihan ketika fungsi `iterateDataLoader()` menerima `training=True`, termasuk dropout pada embedding, bobot attention, dan output sublayer.
2. **`Su`, `M`, dan `y`** dipindahkan ke `device` untuk menyediakan sekuens input, indeks posisi masking, dan target aktual.
3. **`numValidTargets`** menghitung jumlah target yang bukan padding melalui `(y != -1).count_nonzero().item()`.
4. **`optimizer.zero_grad()`** mengosongkan gradien sebelum menghitung gradien untuk batch saat ini.
5. **`yPred`** dihitung melalui `model((Su, M))` untuk menghasilkan logit prediksi terhadap seluruh item aktual pada setiap slot masking.
6. **`loss`** dihitung melalui `criterion(yPred.flatten(0, 1), y.flatten(0, 1))`. Target padding bernilai $-1$ diabaikan.
7. **`loss.backward()`** menghitung gradien terhadap item embedding, positional embedding, parameter Multi-Head Self-Attention, Layer Normalization, PFFN, proyeksi prediksi, dan bias output. Karena weight tying, gradien dari jalur embedding input dan output terakumulasi pada matriks item embedding yang sama.
8. **`optimizer.step()`** memperbarui parameter model menggunakan Adam.
9. **`totalLoss` dan `totalValidTargets`** mengakumulasi `loss.item() * numValidTargets` dan jumlah target valid. Setelah seluruh batch selesai, `totalLoss` dibagi dengan `totalValidTargets` dan dikembalikan sebagai rata-rata training loss. Hasilnya disimpan dalam `trainLossHistory`.

Untuk $D$ batch, rata-rata loss satu epoch dihitung menggunakan persamaan berikut.

$$
\mathcal L_{\mathrm{epoch}}=
\frac{\sum_{b=1}^{D}N_b\mathcal L_b}{\sum_{b=1}^{D}N_b}.
$$

| Simbol Matematis                | Variabel dalam Kode             | Penjelasan                                                |
| :------------------------------ | :------------------------------ | :-------------------------------------------------------- |
| $D$                           | `len(loader)`                 | Jumlah batch dalam satu epoch.                            |
| $b$                           | Indeks batch                    | Batch yang sedang diproses.                               |
| $N_b$                         | `numValidTargets`             | Jumlah target valid pada batch ke-$b$.                  |
| $\mathcal L_b$                | `loss.item()`                 | Rata-rata cross-entropy target valid pada batch ke-$b$. |
| $\sum_b N_b\mathcal L_b$      | `totalLoss` sebelum pembagian | Akumulasi loss seluruh target valid.                      |
| $\sum_b N_b$                  | `totalValidTargets`           | Jumlah seluruh target valid dalam satu epoch.             |
| $\mathcal L_{\mathrm{epoch}}$ | `totalLoss` setelah pembagian | Rata-rata loss seluruh target valid dalam satu epoch.     |

Dengan cara ini, batch terakhir yang lebih kecil dan batch dengan jumlah target masking berbeda mendapat bobot sesuai jumlah target valid. Penggunaan `torch.set_grad_enabled(training)` memastikan bahwa perhitungan gradien hanya diaktifkan selama pelatihan. Perhitungan rata-rata mengasumsikan DataLoader tidak kosong dan setidaknya memiliki satu target valid.

### Validasi dan Early Stopping

Setelah setiap epoch, `iterateDataLoader(valLoader, False)` mengaktifkan mode evaluasi melalui `model.train(False)` dan menonaktifkan perhitungan gradien melalui `torch.set_grad_enabled(False)`. Dropout pada `nn.Dropout` dinonaktifkan oleh mode evaluasi, sedangkan dropout pada `F.scaled_dot_product_attention()` dinonaktifkan secara eksplisit melalui `dropout_p=0.0`.

Berbeda dengan pelatihan yang memilih beberapa posisi secara acak, validasi menggunakan satu posisi masking tetap pada item terakhir dalam `historiesVal`. Karena `historiesVal` dibentuk melalui `history[:-1]`, item tersebut merupakan interaksi kedua terakhir dari riwayat lengkap pengguna. Item terakhir yang digunakan sebagai target pengujian belum tersedia pada tahap validasi.

$$
\begin{aligned}
\mathcal S_{\mathrm{val}}^u&=(S_1^u,\ldots,S_{J-1}^u),\\
t_{\mathrm{val}}&=\min(J-1,N),\\
\mathbf M^{\mathrm{val}}&=(t_{\mathrm{val}}),\\
y^{\mathrm{val}}&=S_{J-1}^u.
\end{aligned}
$$

Model menggunakan maksimal $N-1$ interaksi sebelum target sebagai konteks validasi karena satu posisi input ditempati token `[MASK]`. Padding kanan tetap ditambahkan apabila jumlah interaksi termasuk target kurang dari $N$.

Untuk satu batch validasi, setiap pengguna memiliki satu target aktual sehingga jumlah target valid sama dengan jumlah sampel.

$$
\mathcal L_{\mathrm{val}}=-\frac{1}{B}\sum_{q=1}^{B}
\log P^{O,\mathrm{val}}_{q,1,y_q^{\mathrm{val}}}.
$$

Rata-rata loss seluruh sampel validasi disimpan dalam `valLossHistory`. Posisi masking validasi yang tetap menjaga konsistensi pengukuran validation loss antar-epoch. Training loss dan validation loss menggunakan fungsi cross-entropy yang sama, tetapi mengukur pola masking berbeda: pelatihan dapat menggunakan konteks dua arah pada posisi internal, sedangkan validasi memprediksi item terakhir berdasarkan konteks sebelumnya. Oleh karena itu, selisih kedua loss tidak dengan sendirinya membuktikan overfitting.

Jika `valLoss < bestValLoss`, fungsi menyimpan nomor epoch berbasis 1 pada `bestEpoch`, menyalin parameter dengan `deepcopy(model.state_dict())`, dan mengatur `patienceCounter` ke 0. Jika validation loss tetap atau meningkat, penghitung bertambah satu. Dengan `patience=3`, pelatihan berhenti setelah **3 epoch berturut-turut** tanpa perbaikan.

Di akhir pelatihan, `model.load_state_dict(bestModelState)` memulihkan parameter dari epoch terbaik. Fungsi mengembalikan kamus berisi `bestEpoch`, `bestValLoss`, `trainLossHistory`, dan `valLossHistory`. Riwayat loss dapat digunakan untuk menampilkan perubahan training loss, validation loss, dan epoch terbaik.

Untuk pengujian, `BERT4RecDataset(histories, ..., training=False)` menggunakan riwayat lengkap dan memasking interaksi terakhir, yaitu $S_J^u$. Setelah pelatihan selesai, model terbaik digunakan untuk menghitung logit dan test loss. Evaluasi pemeringkatan dapat menggunakan HR@K, NDCG@K, dan MRR@K. Metrik tersebut mengevaluasi posisi target dalam daftar kandidat item, bukan hanya probabilitas target yang diukur oleh cross-entropy.

---

## 4. Contoh Hitungan Sederhana

Misalkan model mempelajari riwayat interaksi seorang pengguna dengan memprediksi item yang dimasking. Untuk mempermudah perhitungan, digunakan 4 film, `sequenceLengthInput=sequenceLengthMax=3`, `embedDim=2`, dua attention head (`numOfAttentionHeads=2`), satu blok Transformer (`numOfTransformerBlocks=1`), `maskProportions=1/3`, dan `dropout=0.0`. Parameter berikut dipilih untuk ilustrasi.

- **Kumpulan item:** $\mathcal V=\{A,B,C,D\}$ dengan indeks masing-masing $0,1,2,3$. Token `[MASK]` memiliki indeks 4 dan token `[PAD]` memiliki indeks 5.
- **Riwayat pelatihan pengguna:** $\mathcal S_{\mathrm{train}}^u=(A,B,C)$, dengan posisi kedua dipilih untuk masking.
- **Item embedding:** $\mathbf E_A=[0.8,0.1]$, $\mathbf E_B=[0.1,0.8]$, $\mathbf E_C=[0.2,0.8]$, dan $\mathbf E_D=[0.8,0.2]$. Embedding token `[MASK]` adalah $[0.3,0.4]$ dan embedding token `[PAD]` adalah $[0,0]$.
- **Positional embedding:** $\mathbf P_1=[0.2,-0.1]$, $\mathbf P_2=[-0.3,0.6]$, dan $\mathbf P_3=[0.8,0.2]$.
- **Parameter Multi-Head Self-Attention:** $\mathbf W^Q=\mathbf W^K=\mathbf W^V=\mathbf I_2$, dengan $\mathbf I_2$ sebagai matriks identitas berukuran $(2,2)$. Matriks output projection adalah $\mathbf W^O=\begin{bmatrix}1&0.5\\0&1\end{bmatrix}$.
- **Parameter Layer Normalization:** $\boldsymbol\gamma=[1,1]$, $\boldsymbol\beta=[0,0]$, dan $\epsilon=10^{-5}$ pada kedua Layer Normalization.
- **Parameter PFFN:** $\mathbf W^{(1)}$ dan $\mathbf W^{(2)}$ ditentukan di bawah, dengan bias $\mathbf b^{(1)}=\mathbf 0_8$ dan $\mathbf b^{(2)}=\mathbf 0_2$.
- **Parameter layer prediksi:** $\mathbf W^P=\mathbf I_2$, $\mathbf b^P=[0,0]$, dan $\mathbf b^O=[0,0,0,0]$.

$$
\mathbf W^{(1)}=\begin{bmatrix}
1&0&1&0&0.5&0&1&1\\
0&1&0&1&0&0.5&1&-1
\end{bmatrix},\qquad
\mathbf W^{(2)}=\begin{bmatrix}
0.5&0\\
0&0.5\\
0.5&0\\
0&0.5\\
0.5&0\\
0&0.5\\
0.25&0.25\\
0.25&-0.25
\end{bmatrix}.
$$

Contoh ini menggunakan riwayat pelatihan yang sudah dipisahkan dari target validasi dan pengujian. Bobot ditentukan secara manual untuk mempermudah perhitungan, bukan diambil dari distribusi inisialisasi default. Perhitungan ditampilkan untuk satu sekuens dengan dimensi batch dihilangkan. Hasil numerik dibulatkan menjadi enam angka desimal, sedangkan perhitungan berikutnya menggunakan nilai sebelum pembulatan.

**Langkah Perhitungan:**

1. **`Su`, `M`, dan `y` (Input dan Target).** Tentukan jumlah posisi yang akan dimasking berdasarkan panjang sekuens aktual dan proporsi masking.

   $$
   \begin{aligned}
   t&=N=3,\\
   k_{\max}&=\max(1,\operatorname{round}(\tfrac13\times3))=1,\\
   k&=\max(1,\operatorname{round}(\tfrac13\times3))=1.
   \end{aligned}
   $$

   Misalkan posisi kedua terpilih dari hasil permutasi acak.

   $$
   \mathcal S_u=(A,B,C),\qquad
   \mathcal M=\{2\},\qquad
   \mathbf y=(B).
   $$

   Dengan indeks item dan posisi berbasis 0, kode menghasilkan `Su=[0,1,2]`, `M=[1]`, dan `y=[1]`. Tidak diperlukan padding karena $t=N$ dan $k=k_{\max}$.
2. **`SuMask` dan `attnMask` (Masked Sequence dan Padding Attention Mask).** Gantikan item pada posisi kedua dengan token `[MASK]`.

   $$
   \mathcal S'_u=(A,[\mathrm{MASK}],C)=(0,4,2).
   $$

   Karena tidak terdapat token padding, seluruh posisi dapat digunakan sebagai Key.

   $$
   \mathbf C_{\mathrm{pad}}=
   \begin{bmatrix}
   0&0&0\\
   0&0&0\\
   0&0&0
   \end{bmatrix}.
   $$

   `attnMask` bernilai `True` pada ketiga posisi Key dan memiliki bentuk `(1, 1, 1, 3)` jika dimensi batch disertakan. Tidak terdapat causal mask, sehingga posisi pertama dapat mengakses posisi ketiga dan sebaliknya.
3. **`EItem` dan `H` (Item Embedding dan Positional Embedding).** Ambil embedding berdasarkan sekuens masking, kemudian jumlahkan dengan embedding posisi. Dropout tidak mengubah nilai karena `dropout=0.0`.

   $$
   \begin{aligned}
   \mathbf H_1^{(0)}&=[0.8,0.1]+[0.2,-0.1]=[1,0],\\
   \mathbf H_2^{(0)}&=[0.3,0.4]+[-0.3,0.6]=[0,1],\\
   \mathbf H_3^{(0)}&=[0.2,0.8]+[0.8,0.2]=[1,1].
   \end{aligned}
   $$

   $$
   \mathbf X=\mathbf H^{(0)}=
   \begin{bmatrix}
   1&0\\
   0&1\\
   1&1
   \end{bmatrix}.
   $$
4. **`Q`, `K`, dan `V` (Query, Key, dan Value Projection).** Proyeksikan representasi input menggunakan tiga matriks identitas, kemudian bagi representasi menjadi dua attention head.

   $$
   d_h=\frac{d}{h}=\frac22=1.
   $$

   Karena matriks proyeksi merupakan matriks identitas, sebelum pembagian head diperoleh $\mathbf Q=\mathbf K=\mathbf V=\mathbf X$. Setelah pembagian head, diperoleh

   $$
   \mathbf Q_1=\mathbf K_1=\mathbf V_1=
   \begin{bmatrix}1\\0\\1\end{bmatrix},\qquad
   \mathbf Q_2=\mathbf K_2=\mathbf V_2=
   \begin{bmatrix}0\\1\\1\end{bmatrix}.
   $$

   Setiap head memiliki representasi berukuran $(3,1)$. Jika dimensi batch disertakan, `Q`, `K`, dan `V` masing-masing berukuran $(1,2,3,1)$.
5. **`S` (Scaled Dot-Product Attention).** Hitung skor attention untuk setiap head. Karena $d_h=1$, faktor skala $\sqrt{d_h}=1$.

   $$
   \begin{aligned}
   \mathbf Z_1&=\frac{1}{\sqrt1}
   \begin{bmatrix}1\\0\\1\end{bmatrix}
   \begin{bmatrix}1&0&1\end{bmatrix}
   =\begin{bmatrix}1&0&1\\0&0&0\\1&0&1\end{bmatrix},\\
   \mathbf Z_2&=\frac{1}{\sqrt1}
   \begin{bmatrix}0\\1\\1\end{bmatrix}
   \begin{bmatrix}0&1&1\end{bmatrix}
   =\begin{bmatrix}0&0&0\\0&1&1\\0&1&1\end{bmatrix}.
   \end{aligned}
   $$

   Padding mask bernilai nol sehingga $\widehat{\mathbf Z}_a=\mathbf Z_a$. Terapkan softmax pada setiap baris. Untuk baris pertama head pertama, diperoleh

   $$
   \begin{aligned}
   (A_1)_{11}&=\frac{e^1}{e^1+e^0+e^1}\approx0.422319,\\
   (A_1)_{12}&=\frac{e^0}{e^1+e^0+e^1}\approx0.155362,\\
   (A_1)_{13}&=\frac{e^1}{e^1+e^0+e^1}\approx0.422319.
   \end{aligned}
   $$

   $$
   \mathbf A_1\approx\begin{bmatrix}
   0.422319&0.155362&0.422319\\
   0.333333&0.333333&0.333333\\
   0.422319&0.155362&0.422319
   \end{bmatrix},\qquad
   \mathbf A_2\approx\begin{bmatrix}
   0.333333&0.333333&0.333333\\
   0.155362&0.422319&0.422319\\
   0.155362&0.422319&0.422319
   \end{bmatrix}.
   $$

   Hitung agregasi Value berdasarkan bobot attention. Karena dropout tidak aktif, $\mathbf S_a=\mathbf A_a\mathbf V_a$.

   $$
   \begin{aligned}
   (S_1)_{11}&\approx(0.422319\times1)+(0.155362\times0)+(0.422319\times1)\\
   &\approx0.844638.
   \end{aligned}
   $$

   $$
   \mathbf S_1\approx\begin{bmatrix}0.844638\\0.666667\\0.844638\end{bmatrix},\qquad
   \mathbf S_2\approx\begin{bmatrix}0.666667\\0.844638\\0.844638\end{bmatrix}.
   $$

   Seluruh komputasi skor, padding mask, softmax, dropout, dan agregasi Value tersebut dihitung melalui `F.scaled_dot_product_attention()` pada kode.
6. **`C` dan `MH` (Multi-Head Self-Attention).** Gabungkan output kedua attention head pada dimensi fitur, kemudian lakukan output projection.

   $$
   \mathbf C\approx\begin{bmatrix}
   0.844638&0.666667\\
   0.666667&0.844638\\
   0.844638&0.844638
   \end{bmatrix}.
   $$

   $$
   \begin{aligned}
   \mathbf{MH}&=\mathbf C\mathbf W^O\\
   &\approx\begin{bmatrix}
   0.844638&0.666667\\
   0.666667&0.844638\\
   0.844638&0.844638
   \end{bmatrix}
   \begin{bmatrix}1&0.5\\0&1\end{bmatrix}\\
   &\approx\begin{bmatrix}
   0.844638&1.088985\\
   0.666667&1.177971\\
   0.844638&1.266956
   \end{bmatrix}.
   \end{aligned}
   $$
7. **`R1` dan `A0` (Residual Connection dan Layer Normalization Pertama).** Tambahkan output Multi-Head Self-Attention pada representasi awal.

   $$
   \begin{aligned}
   \mathbf R_1&=\mathbf X+\mathbf{MH}\\
   &\approx\begin{bmatrix}
   1.844638&1.088985\\
   0.666667&2.177971\\
   1.844638&2.266956
   \end{bmatrix}.
   \end{aligned}
   $$

   Untuk posisi pertama, rata-rata dan variansnya adalah

   $$
   \begin{aligned}
   \mu_1&\approx\frac{1.844638+1.088985}{2}=1.4668115,\\
   \sigma_1^2&\approx\frac{(1.844638-1.4668115)^2+(1.088985-1.4668115)^2}{2}\\
   &\approx0.142753.
   \end{aligned}
   $$

   Dengan $\epsilon=10^{-5}$, $\boldsymbol\gamma=[1,1]$, dan $\boldsymbol\beta=[0,0]$, Layer Normalization pada seluruh posisi menghasilkan

   $$
   \mathbf A^0\approx\begin{bmatrix}
   0.999965&-0.999965\\
   -0.999991&0.999991\\
   -0.999888&0.999888
   \end{bmatrix}.
   $$
8. **`pffnHidden` dan `pffn` (Position-Wise Feed-Forward Network).** Proyeksikan representasi dari dimensi 2 menjadi 8, kemudian terapkan GELU.

   $$
   \mathbf U=\mathbf A^0\mathbf W^{(1)}+\mathbf b^{(1)}.
   $$

   Untuk posisi pertama, diperoleh

   $$
   \mathbf U_1\approx[0.999965,-0.999965,0.999965,-0.999965,
   0.499982,-0.499982,0,1.999930].
   $$

   Contoh perhitungan GELU pada elemen pertama adalah

   $$
   \begin{aligned}
   G_{11}&=\operatorname{GELU}(U_{11})\\
   &=\frac{U_{11}}{2}\left(1+\operatorname{erf}(U_{11}/\sqrt2)\right)\\
   &\approx0.841307.
   \end{aligned}
   $$

   Hasil aktivasi pada posisi pertama adalah

   $$
   \mathbf G_1\approx[0.841307,-0.158658,0.841307,-0.158658,
   0.345716,-0.154266,0,1.954424].
   $$

   Proyeksikan kembali representasi seluruh posisi ke dimensi 2.

   $$
   \begin{aligned}
   \mathbf F&=\mathbf G\mathbf W^{(2)}+\mathbf b^{(2)}\\
   &\approx\begin{bmatrix}
   1.502771&-0.724397\\
   -0.247166&1.025574\\
   -0.247175&1.025444
   \end{bmatrix}.
   \end{aligned}
   $$

   Misalnya, koordinat pertama pada posisi pertama diperoleh dari

   $$
   F_{11}\approx0.5(0.841307+0.841307+0.345716)+0.25(0+1.954424)
   \approx1.502771.
   $$
9. **`R2` dan `H` (Residual Connection dan Layer Normalization Kedua).** Tambahkan output PFFN pada representasi setelah normalisasi pertama.

   $$
   \begin{aligned}
   \mathbf R_2&=\mathbf A^0+\mathbf F\\
   &\approx\begin{bmatrix}
   2.502736&-1.724362\\
   -1.247157&2.025566\\
   -1.247063&2.025332
   \end{bmatrix}.
   \end{aligned}
   $$

   Normalisasi kembali representasi tersebut untuk menghasilkan output blok Transformer.

   $$
   \mathbf H^{(1)}=\operatorname{LayerNorm}_2(\mathbf R_2)
   \approx\begin{bmatrix}
   0.999999&-0.999999\\
   -0.999998&0.999998\\
   -0.999998&0.999998
   \end{bmatrix}.
   $$

   Karena hanya digunakan satu blok Transformer, $\mathbf H^{(L)}=\mathbf H^{(1)}$.
10. **`HM`, `HP`, dan `EItemShared` (Masked Representation dan Prediction Layer).** Ambil representasi posisi kedua menggunakan indeks masking `M=[1]`.

    $$
    \mathbf H^m\approx\begin{bmatrix}-0.999998&0.999998\end{bmatrix}.
    $$

    Karena $\mathbf W^P=\mathbf I_2$ dan $\mathbf b^P=\mathbf0$, proyeksi linear mempertahankan representasi tersebut. Terapkan GELU untuk memperoleh representasi prediksi.

    $$
    \begin{aligned}
    \mathbf U^P&=\mathbf H^m\mathbf W^P+\mathbf b^P\approx[-0.999998,0.999998],\\
    \mathbf G^P&=\operatorname{GELU}(\mathbf U^P)\approx[-0.158655,0.841343].
    \end{aligned}
    $$

    Ambil matriks embedding item aktual tanpa menyertakan kedua token khusus.

    $$
    \mathbf E=\begin{bmatrix}
    0.8&0.1\\
    0.1&0.8\\
    0.2&0.8\\
    0.8&0.2
    \end{bmatrix}.
    $$
11. **`output` (Logit Prediksi).** Hitung perkalian titik antara representasi prediksi dan embedding setiap kandidat item, kemudian tambahkan bias output.

    $$
    \begin{aligned}
    O_A&\approx(-0.158655\times0.8)+(0.841343\times0.1)=-0.042790,\\
    O_B&\approx(-0.158655\times0.1)+(0.841343\times0.8)=0.657209,\\
    O_C&\approx(-0.158655\times0.2)+(0.841343\times0.8)=0.641343,\\
    O_D&\approx(-0.158655\times0.8)+(0.841343\times0.2)=0.041344.
    \end{aligned}
    $$

    $$
    \mathbf O\approx\begin{bmatrix}-0.042790&0.657209&0.641343&0.041344\end{bmatrix}.
    $$

    Hasil `forward()` memiliki ukuran $(1,1,4)$ apabila dimensi batch disertakan. Film $B$ memiliki logit tertinggi, diikuti film $C$, $D$, dan $A$.
12. **`softmax` dan `loss` (Probabilitas Prediksi dan Cloze Loss).** Terapkan softmax untuk menginterpretasikan logit sebagai probabilitas kandidat item. Untuk film $B$, diperoleh

    $$
    P^O_B=\frac{e^{0.657209}}{e^{-0.042790}+e^{0.657209}+e^{0.641343}+e^{0.041344}}\approx0.331014.
    $$

    $$
    \mathbf P^O\approx[0.164377,0.331014,0.325804,0.178805].
    $$

    Karena hanya terdapat satu target aktual, yaitu film $B$ dengan indeks 1, jumlah target valid adalah $N_{\mathrm{valid}}=1$. Cloze loss dihitung menggunakan negative log-likelihood probabilitas target.

    $$
    \begin{aligned}
    \mathcal L_{\mathrm{Cloze}}&=-\frac{1}{1}\log P^O_B\\
    &\approx-\log(0.331014)\\
    &\approx\mathbf{1.105594}.
    \end{aligned}
    $$

    Pada kode, hasil yang ekuivalen diperoleh langsung dari logit melalui `nn.CrossEntropyLoss(ignore_index=-1)` tanpa menghitung softmax terlebih dahulu.

Film $B$ berhasil menempati peringkat pertama, tetapi probabilitas prediksinya masih mendekati probabilitas film $C$. Hal ini menunjukkan bahwa peringkat yang benar tidak selalu menghasilkan loss mendekati nol. Untuk distribusi seragam atas empat item, cross-entropy adalah $-\log(1/4)\approx1.386294$, sedangkan loss pada contoh ini adalah $1.105594$.

Selama pelatihan, `loss.backward()` menghitung gradien dari seluruh target valid dan `optimizer.step()` memperbarui parameter model untuk meminimalkan loss tersebut. Nilai pada contoh berasal dari parameter ilustratif yang ditentukan secara manual, bukan hasil pelatihan pada dataset MovieLens 100K.

Untuk prediksi item berikutnya setelah riwayat $(A,B,C)$, satu posisi perlu disediakan bagi token `[MASK]`. Dengan panjang maksimum 3, input inferensi yang telah dimasking menjadi $(B,C,[\mathrm{MASK}])$. Pada implementasi ini, `M=[2]` menunjuk posisi terakhir; representasi posisi tersebut digunakan untuk mengurutkan kandidat item. Berbeda dengan contoh Cloze task yang memasking posisi internal, model tidak menerima item setelah posisi prediksi pada inferensi berikutnya.

---

## 5. Aplikasi Bidirectional Encoder Representations from Transformers for Sequential Recommendation (BERT4Rec)

1. **Rekomendasi Film.** Memprediksi film berikutnya yang kemungkinan akan dipilih pengguna berdasarkan urutan film yang sebelumnya telah ditonton atau diberi rating.
2. **Rekomendasi Produk E-Commerce.** Mempelajari hubungan antarproduk dalam riwayat klik atau pembelian untuk memperkirakan produk berikutnya yang relevan dengan konteks interaksi pengguna.
3. **Rekomendasi Konten Digital.** Mempelajari perubahan preferensi pengguna berdasarkan urutan konsumsi musik, video, atau artikel untuk memberikan rekomendasi yang sesuai dengan riwayat terbaru.
4. **Pemeringkatan Kandidat Item.** Menambahkan token `[MASK]` setelah interaksi terakhir yang diketahui, mengambil representasi kontekstual pada posisi tersebut, kemudian menghitung logit seluruh kandidat menggunakan layer prediksi. Item diurutkan dari logit tertinggi; softmax mempertahankan urutan tersebut.

Pada implementasi ini, `BERT4RecDataset` membentuk sekuens dari **ID film yang diurutkan berdasarkan timestamp**. Timestamp digunakan untuk menentukan urutan interaksi, bukan sebagai fitur input model. Untuk menggunakan informasi seperti genre, nilai rating, atau interval waktu antarinteraksi, diperlukan fitur tambahan dan penyesuaian arsitektur model.

---

## 6. Kelebihan dan Kekurangan Bidirectional Encoder Representations from Transformers for Sequential Recommendation (BERT4Rec)

| Kelebihan (_Pros_)                                                                                                                                                                                                                                           | Kekurangan (_Cons_)                                                                                                                                                                                                                                                                                                                                                 |
| :------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | :-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **Mempelajari Representasi Kontekstual Dua Arah.** Bidirectional Self-Attention memungkinkan model memanfaatkan konteks sebelum dan sesudah posisi item yang dimasking selama pelatihan, sehingga representasi tidak terbatas pada interaksi sebelumnya. | **Kompleksitas Self-Attention Kuadratik.** Self-Attention penuh secara standar memerlukan komputasi $O(N^2d)$ untuk operasi attention dan membentuk matriks bobot berukuran $O(hN^2)$ per sekuens apabila dimaterialisasi. Biaya meningkat untuk sekuens yang panjang, meskipun implementasi attention yang dioptimalkan dapat mengurangi kebutuhan memori. |
| **Memanfaatkan Cloze Task sebagai Sinyal Pelatihan.** Pemilihan posisi masking yang berbeda memungkinkan satu riwayat menyediakan beberapa variasi tugas prediksi tanpa memerlukan label preferensi tambahan.                                            | **Perbedaan Tujuan Pelatihan dan Inferensi.** Pemulihan item pada posisi internal dapat menggunakan konteks dua arah, sedangkan prediksi item berikutnya hanya memiliki konteks historis. Strategi masking perlu memperhatikan perbedaan tersebut.                                                                                                              |
| **Menangkap Hubungan Antaritem Secara Adaptif.** Multi-Head Self-Attention memungkinkan model mempelajari berbagai pola hubungan antaritem melalui beberapa ruang representasi laten.                                                                    | **Sensitif terhadap Hiperparameter dan Strategi Masking.** Proporsi masking, panjang sekuens, dimensi embedding, jumlah blok, dan pengaturan optimasi dapat memengaruhi kualitas rekomendasi dan kecepatan konvergensi.                                                                                                                                         |
| **Mendukung Komputasi Paralel.** Representasi seluruh posisi sekuens dapat diproses secara paralel dalam blok Transformer tanpa harus mengikuti komputasi rekursif seperti pada RNN.                                                                     | **Biaya Prediksi pada Katalog Item Besar.** Layer prediksi dengan full softmax memerlukan skor untuk seluruh kandidat item. Biaya komputasi proyeksi output meningkat seiring jumlah item dan jumlah posisi masking yang diprediksi.                                                                                                                            |
| **Mempelajari Preferensi Pengguna yang Dinamis.** Representasi pengguna dibentuk dari konteks riwayat interaksi sehingga dapat berubah ketika terdapat interaksi baru tanpa memerlukan embedding pengguna yang eksplisit pada arsitektur dasarnya.       | **Menghadapi Masalah Cold-Start dan Data Sparsity.** Riwayat yang sangat pendek memberikan konteks terbatas, sedangkan item baru tanpa interaksi belum memiliki representasi yang dipelajari secara memadai oleh model berbasis ID.                                                                                                                             |
| **Menggunakan Item Embedding Bersama.** Weight tying memungkinkan embedding item dipelajari melalui perannya sebagai input dan kandidat prediksi, sekaligus mengurangi jumlah parameter dibandingkan penggunaan dua tabel embedding terpisah.            | **Membutuhkan Sumber Daya dan Tuning Pelatihan.** Arsitektur Transformer dapat membutuhkan pelatihan lebih intensif daripada model rekomendasi sederhana, serta berisiko overfitting pada data terbatas. Keunggulan kualitas dibandingkan metode lain tidak dijamin untuk setiap dataset dan konfigurasi.                                                       |
