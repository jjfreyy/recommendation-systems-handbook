from pathlib import Path
from sklearn.metrics import confusion_matrix
from typing import Any
from urllib.request import urlretrieve
from zipfile import ZipFile

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import torch

sns.set_theme(style='whitegrid')

def downloadDataset():
  pathRes = Path.cwd().parent.parent / 'res'
  
  # Menentukan direktori utama dan lokasi file dataset MovieLens 100K.
  pathMl = pathRes / 'data/movielens'
  pathZip = pathMl / 'ml-100k.zip'
  pathRatings = pathMl / 'ml-100k' / 'u.data'
  pathItem = pathMl / 'ml-100k' / 'u.item'

  # Membuat direktori penyimpanan jika belum tersedia.
  pathMl.mkdir(parents=True, exist_ok=True)

  # Mengunduh dataset MovieLens 100K jika file ZIP belum tersedia.
  if not pathZip.exists():
    urlretrieve(
      'https://files.grouplens.org/datasets/movielens/ml-100k.zip',
      pathZip,
    )

  # Mengekstrak file rating pengguna jika belum tersedia.
  if not pathRatings.exists():
    with ZipFile(pathZip) as archive:
      archive.extract('ml-100k/u.data', path=pathMl)
      
  if not pathItem.exists():
    with ZipFile(pathZip) as archive:
      archive.extract('ml-100k/u.item', path=pathMl)
      
  return pathRatings, pathItem
# downloadDataset

def loadDataset():
  pathRatings, pathItem = downloadDataset()
  
  # Membaca dataset rating pengguna dan film dari MovieLens 100K.
  df = pd.read_csv(
    pathRatings, 
    sep='\t', 
    header=None,
    usecols=[0, 1, 2, 3],
    names=['userId', 'movieId', 'rating', 'timestamp'],
  )

  # Mengonversi ID pengguna dan film menjadi indeks numerik mulai dari 0.
  df.userId = df.userId.astype('category').cat.codes
  df.movieId = df.movieId.astype('category').cat.codes
  
  # Menghitung jumlah pengguna dan film unik untuk menentukan ukuran tabel embedding.
  numUsers = df.userId.nunique()
  numItems = df.movieId.nunique()

  # Membaca metadata film yang berisi ID dan judul film.
  dfItem = pd.read_csv(
    pathItem,
    sep='|',
    header=None,
    encoding='latin-1',
    usecols=[0, 1],
    names=['id', 'title'],
  )
  # Mengonversi ID film menjadi indeks numerik mulai dari 0.
  dfItem.id = dfItem.id.astype('category').cat.codes
  
  return df, dfItem, numUsers, numItems
# loadDataset

def plotTrainingAndValidationLoss(modelData: dict[str, Any], modelName: str):
  # Menentukan nomor epoch berdasarkan jumlah riwayat training loss.
  epochNumbers = range(1, len(modelData['trainLossHistory']) + 1)

  # Membuat figure dan axes untuk visualisasi loss.
  fig, ax = plt.subplots(figsize=(10, 5))

  # Menampilkan perubahan training loss pada setiap epoch.
  sns.lineplot(
    x=epochNumbers,
    y=modelData['trainLossHistory'],
    marker='o',
    markevery=(49, 50),
    label='Training Loss',
    ax=ax,
  )

  # Menampilkan perubahan validation loss pada setiap epoch.
  sns.lineplot(
    x=epochNumbers,
    y=modelData['valLossHistory'],
    marker='o',
    markevery=(49, 50),
    label='Validation Loss',
    ax=ax,
  )

  # Menandai epoch terbaik dengan garis vertikal putus-putus.
  ax.axvline(
    x=modelData['bestEpoch'],
    color='gray',
    linestyle='--',
    label=f'Best Epoch: {modelData['bestEpoch']}',
  )

  # Menandai titik validation loss terendah pada epoch terbaik.
  ax.scatter(
    modelData['bestEpoch'],
    modelData['bestValLoss'],
    color='red',
    s=80,
    zorder=5,
  )

  # Mengatur judul grafik dan label masing-masing sumbu.
  ax.set(
    title=f'{modelName} Training and Validation Loss',
    xlabel='Epoch',
    ylabel='Loss',
  )

  # Menampilkan legenda dan menyesuaikan tata letak grafik.
  ax.legend()
  plt.tight_layout()
  plt.show()
# plotTrainingAndValidationLoss

def plotConfusionMatrix(
  y: list[float],
  yPred: list[float],
  modelName: str,
):
  # Mengonversi probabilitas prediksi menjadi label biner dengan threshold 0.5.
  yPredBin = [
    int(probability >= 0.5)
    for probability in yPred
  ]

  # Menghitung confusion matrix dari target aktual dan label prediksi.
  matrix = confusion_matrix(
    y,
    yPredBin,
    labels=[0, 1],
  )

  # Membuat figure dan axes untuk visualisasi confusion matrix.
  fig, ax = plt.subplots(figsize=(7, 5))

  # Menampilkan confusion matrix dalam bentuk heatmap.
  sns.heatmap(
    matrix,
    annot=True,
    fmt='d',
    cmap='Blues',
    xticklabels=['Negative', 'Positive'],
    yticklabels=['Negative', 'Positive'],
    ax=ax,
  )

  # Mengatur judul grafik dan label sumbu.
  ax.set(
    title=f'{modelName} Test Confusion Matrix',
    xlabel='Predicted Label',
    ylabel='Actual Label',
  )

  # Menyesuaikan tata letak dan menampilkan grafik.
  plt.tight_layout()
  plt.show()
# plotConfusionMatrix

def plotRankingMetrics(
  Ks: list[int],
  recalls: list[float],
  mrrs: list[float],
  modelName: str,
):
  fig, axes = plt.subplots(2, 1, figsize=(12, 10))

  for ax, values, label, color in(
    (axes[0], recalls, 'Recall@K', 'royalblue'),
    (axes[1], mrrs, 'MRR@K', 'seagreen'),
  ):
    sns.lineplot(
      x=Ks,
      y=values,
      marker='o',
      markersize=10,
      color=color,
      ax=ax,
    )
    
    for x, y in zip(Ks, values):
      ax.annotate(
        f'{y:.6f}',
        (x, y),
        textcoords='offset points',
        xytext=(0, 10),
        ha='center',
        fontsize=13,
      )
      
    ax.set_title(label, fontsize=20)
    ax.set_xlabel('K', fontsize=16)
    ax.set_ylabel('Metric Score', fontsize=16)
    ax.set_xticks(Ks)
    ax.margins(x=0.1, y=0.25)
    ax.ticklabel_format(axis='y', style='plain', useOffset=False)

  fig.suptitle(f'{modelName} Evaluation Metrics', fontsize=24)
  plt.tight_layout()
  plt.show()
# plotRankingMetrics

def plotTopKRecommendations(
  itemIds: list[int],
  scores: list[float],
  modelName: str,
  dfItem: pd.DataFrame|None = None,
):
  if dfItem is None:
    dfItem = loadDataset()[1]
    
  scoreMap = dict(zip(itemIds, scores))

  dfRecommendations = dfItem[dfItem.id.isin(scoreMap)].copy()
  dfRecommendations['score'] = dfRecommendations.id.map(scoreMap)
  dfRecommendations = dfRecommendations.sort_values(
    'score',
    ascending=False,
  ).reset_index(drop=True)

  fig, ax = plt.subplots(figsize=(10, 6))

  sns.barplot(
    data=dfRecommendations,
    x='score',
    y='title',
    hue='title',
    palette='viridis',
    legend=False,
    ax=ax,
  )

  for container in ax.containers:
    ax.bar_label(
      container,
      fmt='%.6f',
      label_type='center',
      color='white',
      fontsize=10,
      fontweight='bold',
    )
    
  ax.set_title(
    f'{modelName} Top-{len(scores)} Recommendations',
    fontsize=20,
  )
  ax.set_xlabel('Recommendation Score', fontsize=16)
  ax.set_ylabel('Title', fontsize=16)

  ax.grid(axis='y', visible=False)
  sns.despine()
  plt.tight_layout()
  plt.show()
# plotTopKRecommendations

def selectTopK(
  scores: torch.Tensor, 
  topk=3,
  excludedItems: torch.Tensor|None = None,
):
  excludedSeen = excludedItems is not None
  
  if excludedSeen:
    scores = scores.clone()
    scores[excludedItems] = -torch.inf
      
  recommendation = torch.topk(scores, topk)
  itemIndices = recommendation.indices
  itemScores = recommendation.values
    
  if excludedSeen:
    recommendationMask = recommendation.values != -torch.inf
    itemIndices = recommendation.indices[recommendationMask]
    itemScores = recommendation.values[recommendationMask]
  # if
    
  return itemIndices, itemScores
# selectTopK
  