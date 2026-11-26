# Gerçek Zamanlı Türk İşaret Dili (TİD) Tanıma ve Seslendirme

KNCO-1027 — Recep Tayyip Erdoğan Üniversitesi, Bilgisayar Mühendisliği (CEN401).

Standart bir bilgisayar kamerasından el, dirsek ve omuz iskeletini çıkarıp izole TİD kelimesini tanıyan, kural tabanlı Türkçe cümle kuran ve çevrimdışı seslendiren masaüstü sistemin ön çalışmasıdır. Üretim omurgası MediaPipe Holistic çıktısının 46 düğüme budanmış hali ve hafif bir ST-GCN modelidir. Ham görüntü diske veya ağa yazılmaz.

Depo: https://github.com/aslibayramtr/tid-realtime-stgcn

## Klasör ve dosya yapısı

```text
on_calisma/
├── data/
│   ├── raw/AUTSL/                         # RGB videolar, split CSV, SignList
│   └── processed/keypoints_v46/{split}/   # (4, 64, 46, 1) float32 .npy
├── src/
│   ├── graph/topology_46.py               # V=46, 59 kenar, normalize Â
│   ├── data_prep/
│   │   ├── normalizer.py                  # omuz merkezi, T=64, (4, 64, 46, 1)
│   │   └── dataset.py                     # 30 sınıf, 0..29 etiket, PyTorch Dataset
│   └── model/stgcn.py                     # STGCN_V46
├── scripts/
│   ├── 01_veri_kontrol.py
│   ├── 02_extract_keypoints.py
│   ├── 03_train_stgcn.py
│   └── 04_eksik_el_karsilastirma.py
├── outputs/
│   ├── checkpoints/best_stgcn_v46.pt
│   └── logs/                              # eğitim ve eksik el raporları
└── docs/                                  # veri/mimari analiz ve ekip rehberi
```

## Kurulum (Windows, Python 3.11)

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Eğitim ve eksik el karşılaştırması (seed=42, batch=32, en fazla 50 epoch, AdamW lr=1e-3):

```powershell
.\.venv\Scripts\python.exe scripts\03_train_stgcn.py
.\.venv\Scripts\python.exe scripts\04_eksik_el_karsilastirma.py
```

`03` sıfır maskelemeli tensörlerle eğitir ve en iyi doğrulama ağırlığını `outputs/checkpoints/best_stgcn_v46.pt` dosyasına yazar. `04` aynı ayarlarla `interpolate_missing=True` kullanır; karşılaştırma `outputs/logs/eksik_el_karsilastirma.md` dosyasındadır. Enterpolasyonlu ağırlık ayrı dosyaya, `best_stgcn_v46_interp.pt`, kaydedilir.

## 30 sınıflı ST-GCN ön çalışma sonuçları

İşaretçiden bağımsız AUTSL alt kümesi: train 3.736, val 591, test 501 (toplam 4.828 video). En iyi doğrulama Top-1 değeri epoch 44'te %73,94'tür. Hiç görülmemiş test kümesi:

| Metrik | Sonuç |
|---|---:|
| Test Top-1 | %68,46 |
| Test Top-5 | %97,41 |
| Makro F1 | 0,6773 |
| CPU çıkarım | 4,15 ms/video (~241 FPS) |
| Disk boyutu | 1,027 MB |
| Parametre | 252.814 |

30 sınıfta rastgele tahmin tabanı %3,33'tür. AUTSL RGB işaretçiden bağımsız taban çizgisi %62,02'dir. Model boyutu 15 MB sınırının, çıkarım süresi 30 ms sınırının altındadır. Eksik el enterpolasyonu, `T=64` yeniden örnekleme güven kanalını komşu karelerle harmanladığı için testte +0,00 puan fark üretmiştir.

## Devam eden süreç

Bu ön çalışma neticesinde elde edilen bulgular ve danışman geri bildirimleri doğrultusunda devam eden süreçte şu adımların izlenmesi planlanmaktadır:

- Mevcut eklem konumu (joint) akışına kemik yönelimi (bone) ve zamansal hareket (motion) eklenmesi; eksik el karelerindeki `(0,0,0)` ataması ile `T=64` harmanlamasının, ölçeklemeden önce bel hizası dinlenme konumuyla düzeltilip Top-1 değerinin yeniden ölçülmesi.
- Top-1 hedeflenen düzeye çıkmazsa, görmek / bakmak ayrımı için yüz düğüm sayısının seçici olarak artırılması ve bunun karmaşıklık ile hıza etkisinin incelenmesi.
- Buna rağmen iddialı bir yükseliş olmazsa CTR-GCN, InfoGCN, uzam-zaman Transformer veya 3D-CNN / Video Swin karşılaştırması; ardından 226 sınıfa ölçekleme ve masaüstü entegrasyonu.

## EK C — Yapay zekâ kullanım beyanı

Problem tanımı, 46 düğümlü iskelet topolojisi seçimi, deneysel analizler, hata yorumları ve geliştirme kararları ekip üyeleri Sena Kamiloğlu ve Aslı Bayram tarafından oluşturulmuştur.

Yapay zekâ araçları (Cursor IDE ve büyük dil modelleri) yalnızca kod yardımı ve hata ayıklama ile dil, imla ve anlatım düzenleme amacıyla kullanılmıştır. Kod yardımı `normalizer.py`, `dataset.py`, `stgcn.py`, `03_train_stgcn.py` ve `04_eksik_el_karsilastirma.py` dosyalarının yazımında sözdizimi hızlandırma ve hata giderme ile sınırlıdır.

Üretilen tüm kod satırları ve rapor metinleri ekip üyeleri tarafından satır satır incelenmiş ve çalıştırılarak doğrulanmıştır. Doğrulanmamış hiçbir kaynak kullanılmamıştır. Hiçbir kişisel veya gizli kurum verisi yapay zekâ araçlarıyla paylaşılmamıştır.
