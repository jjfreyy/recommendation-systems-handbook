import torch

class RankingMetrics:
  """
    Menghitung dan mengakumulasi metrik Recall@K dan Mean Reciprocal
    Rank (MRR@K) untuk mengevaluasi kualitas rekomendasi.

    Evaluasi dilakukan dengan menentukan peringkat item target
    berdasarkan skor prediksi terhadap seluruh item.

    Setiap prediksi memiliki satu item target yang relevan.
    Metrik diakumulasi berdasarkan jumlah seluruh item target,
    sehingga setiap prediksi memiliki bobot yang sama.
  """
  
  def __init__(
    self,
    device:str,
    numOfItems: int,
    K=20,
  ):
    """
      Menginisialisasi parameter evaluasi dan akumulator metrik.

      Args:
        device (str): Perangkat komputasi yang digunakan.
        numOfItems (int): Merepresentasikan simbol m, yaitu
          jumlah seluruh item.
        K (int, optional): Jumlah maksimum peringkat rekomendasi
          yang diperhitungkan dalam evaluasi. Default 20.
    """
    
    # 1. PARAMETER VALIDATION

    # Memastikan K berada dalam rentang jumlah item yang tersedia.
    if not (1 <= K <= numOfItems):
      raise ValueError(f'K must be between [1, {numOfItems}], got {K}.')
    
    self.K = K
    
    # 2. METRIC INITIALIZATION

    # numOfHits: Akumulator jumlah item target dalam Top-K.
    # rrSum: Akumulator nilai reciprocal rank seluruh prediksi.
    # totalValidTargets: Jumlah seluruh item target yang diproses.
    # Akumulator tensor disimpan pada perangkat komputasi untuk
    # menghindari transfer nilai ke CPU pada setiap iterasi.
    self.numOfHits = torch.zeros((), dtype=torch.long, device=device)
    self.rrSum = torch.zeros((), device=device)
    self.totalValidTargets = 0
  # __init__
  
  def aggregate(self):
    """
      Menghitung Recall@K dan MRR@K berdasarkan hasil akumulasi
      seluruh prediksi.

      Returns:
        tuple[torch.Tensor, torch.Tensor]:
          recall: Proporsi item target dalam K peringkat teratas.
          mrr: Rata-rata reciprocal rank seluruh prediksi.

      Raises:
        ValueError: Jika tidak terdapat item target yang diproses.
    """
    
    # 1. EVALUATION VALIDATION

    # Memastikan terdapat item target untuk menghindari
    # pembagian dengan 0.
    if self.totalValidTargets <= 0:
      raise ValueError('totalValidTargets must be > 0.')
    
    # 2. RECALL@K

    # Persamaan: Recall@K = numOfHits / N
    # Mengukur proporsi keberhasilan model dalam menempatkan
    # item target di antara K peringkat teratas.
    recall = self.numOfHits / self.totalValidTargets
    
    # 3. MEAN RECIPROCAL RANK (MRR@K)

    # Persamaan: MRR@K = rrSum / N
    # Mengukur kualitas peringkat dengan memberikan kontribusi
    # lebih besar kepada item target pada posisi teratas.
    # Seluruh item target diperhitungkan dalam penyebut.
    mrr = self.rrSum / self.totalValidTargets
    
    return recall, mrr
  # aggregate
  
  def reset(self):
    """
      Mengatur ulang seluruh akumulator metrik sebelum
      memulai proses evaluasi baru.
    """

    # 1. METRIC RESET

    # zero_(): Mengatur nilai tensor menjadi 0 tanpa
    # mengalokasikan tensor baru.
    self.numOfHits.zero_()
    self.rrSum.zero_()
    self.totalValidTargets = 0
  # reset
  
  @torch.no_grad()
  def update(
    self, 
    targets: torch.Tensor, 
    scores: torch.Tensor|None = None, 
  ):
    """
      Menghitung dan mengakumulasi hit serta reciprocal rank
      berdasarkan skor prediksi pada setiap batch.

      Args:
        targets (torch.Tensor): Vektor indeks item target y
          berukuran (B,).
        scores (torch.Tensor | None, optional): Matriks skor
          prediksi berukuran (B, m). Jika None, hanya jumlah
          item target yang diakumulasi. Default None.

      Returns:
        tuple[torch.Tensor, torch.Tensor] | None:
          hits: Vektor boolean keberhasilan prediksi berukuran (B,).
          rr: Vektor reciprocal rank berukuran (B,).

          Mengembalikan None jika scores bernilai None.
    """
    
    # 1. TARGET COUNT ACCUMULATION

    # Persamaan: N = N + B
    # Mengakumulasi jumlah seluruh item target, termasuk
    # item target yang berada di luar K peringkat teratas.
    self.totalValidTargets += len(targets)
    
    # Mengabaikan perhitungan metrik jika skor tidak diberikan.
    if scores is None: return
    
    # 2. ITEM INDEX INITIALIZATION

    # itemIds: Vektor indeks seluruh item berukuran (m,).
    # Digunakan untuk menentukan urutan item dengan skor yang sama.
    itemIds = torch.arange(scores.size(1), device=scores.device)
    
    # 3. TARGET SCORE EXTRACTION

    # Persamaan: p_b = O_(b, y_b)
    # gather(dim=1, ...): Mengambil skor item target pada
    # setiap prediksi secara independen.
    # yScores: Matriks skor target berukuran (B, 1).
    yScores = scores.gather(dim=1, index=targets[:, None])
    
    # 4. TARGET RANK COMPUTATION

    # Persamaan:
    # rho_b = 1 + sum_j(1[O_(b,j) > p_b] +
    #                   1[O_(b,j) = p_b dan j < y_b])
    # Menghitung jumlah item yang memiliki skor lebih tinggi
    # daripada skor item target tanpa melakukan pengurutan.
    # Jika terdapat skor yang sama, item dengan indeks lebih
    # kecil memperoleh peringkat yang lebih tinggi.
    # yRank: Vektor peringkat item target berukuran (B,).
    yRank = (
      (scores > yScores) |
      (
        (scores == yScores) & 
        (itemIds < targets[:, None])
      )
    ).sum(dim=1) + 1
    
    # 5. TOP-K HIT COMPUTATION

    # Persamaan: hit_b = 1[rho_b <= K]
    # True: Item target berada dalam K peringkat teratas.
    # False: Item target berada di luar K peringkat teratas.
    # hits: Vektor boolean berukuran (B,).
    hits = yRank <= self.K
    
    # 6. RECIPROCAL RANK COMPUTATION

    # Persamaan: q_b = hit_b / rho_b
    # Menghitung kebalikan peringkat item target jika berada
    # dalam K peringkat teratas, dan 0 jika berada di luar Top-K.
    # rr: Vektor reciprocal rank berukuran (B,).
    rr = hits / yRank
    
    # 7. METRIC ACCUMULATION

    # Persamaan: numOfHits = numOfHits + sum_b(hit_b)
    # Mengakumulasi jumlah prediksi yang berhasil menempatkan
    # item target dalam K peringkat teratas.
    self.numOfHits += hits.sum()
    
    # Persamaan: rrSum = rrSum + sum_b(q_b)
    # Mengakumulasi reciprocal rank seluruh prediksi.
    self.rrSum += rr.sum()
    
    return hits, rr
  # update
# RankingMetrics
