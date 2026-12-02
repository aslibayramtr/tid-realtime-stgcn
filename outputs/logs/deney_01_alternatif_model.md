# Deney 01 — Alternatif Model Karsilastirmasi

Veri: mevcut V=46 joint tensörleri. Bone, motion, eksik el ve yüz düğümü eklenmedi.
Bölünme: train 3736 / val 591 / test 501. Seed=42, batch=32, 50 epoch, AdamW lr=1e-3.
Taban çizgi ağırlığı yeniden eğitilmedi; sayılar mevcut ST-GCN test raporundandır.

En yüksek test Top-1: **SkeletonBiGRU_Attn**

| Model | Test Top-1 (%) | Test Top-5 (%) | Makro F1 | Parametre | Boyut (MB) | CPU (ms) | En iyi epoch | Val Top-1 (%) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| STGCN_V46 | 68.46 | 97.41 | 0.6773 | 252814 | 1.027 | 4.15 | - | 73.94 |
| SkeletonBiGRU_Attn | 88.02 | 99.20 | 0.8810 | 184862 | 0.713 | 2.74 | 41 | 92.72 |
| MultiScale_STGCN | 69.46 | 98.40 | 0.6833 | 530350 | 2.097 | 9.14 | 37 | 73.60 |
