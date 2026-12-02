# Deney 02 — Bone ve Motion Akislari

Model: SkeletonBiGRU_Attn. Girdi: Joint (4) + Bone (3) + Motion (3) = 10 kanal.
Bone ve motion diskteki .npy dosyalarina yazilmaz; her ornek okunurken hesaplanir.
Eksik el maskesi bu adimda degistirilmedi. Seed=42, batch=32, 50 epoch.

| Model | Test Top-1 (%) | Test Top-5 (%) | Makro F1 | Parametre | Boyut (MB) | CPU (ms) |
|---|---:|---:|---:|---:|---:|---:|
| STGCN_V46 (Sadece Joint) | 68.46 | 97.41 | 0.6773 | 252814 | 1.027 | 4.15 |
| SkeletonBiGRU_Attn (Sadece Joint) | 88.02 | 99.20 | 0.8810 | 184862 | 0.713 | 2.74 |
| SkeletonBiGRU_Attn (Joint+Bone+Motion) | 91.42 | 99.40 | 0.9145 | 220190 | 0.847 | 2.94 |

J+B+M en iyi epoch: 23 (val Top-1 %96.11).
Joint Deney 1 Top-1 farki: +3.40 puan.

## Sinif karisikligi degisimi

Deney 1 Joint modeli salt okunur yuklendi. Eksik el maskesine dokunulmadi.

| Gercek -> Tahmin | Joint adet | J+B+M adet | Fark |
|---|---:|---:|---:|
| gormek -> bakmak | 4 | 1 | -3 |
| evet -> hoscakal | 2 | 1 | -1 |
| okul -> yemek | 0 | 0 | +0 |
| yarin -> nasil | 0 | 0 | +0 |
| cay -> ev | 1 | 1 | +0 |
| yemek -> ev | 3 | 3 | +0 |
| anne -> ben | 0 | 3 | +3 |
| hoscakal -> icmek | 1 | 2 | +1 |
| yarin -> icmek | 0 | 2 | +2 |
| tesekkur -> neden | 0 | 2 | +2 |
| okul -> beklemek | 2 | 2 | +0 |
| kim -> bakmak | 4 | 2 | -2 |
| ben -> kotu | 1 | 2 | +1 |

## Sifir el koordinati iceren test videolari

Sol veya sag elin karelerinin %20 inden fazlasinda xyz sifir olan video: 133 / 501.
Kayitli guven kanali el dugumlerinde sifir oldugu icin ayrim koordinat maskesinden yapildi. Maskeleme kurali degistirilmedi.

- Sifir el koordinati hata orani: Joint %14.29, J+B+M %12.78
- Diger videolar hata orani: Joint %11.14, J+B+M %7.07
