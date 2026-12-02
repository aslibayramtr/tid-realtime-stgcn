# Deney 03 — Eksik El Cozum Karari

Model: SkeletonBiGRU_Attn. Akis: doldurma sonrasi Joint + Bone + Motion.
Doldurma, T=64 olarak kaydedilmis eklem dizisinde ve bone/motion hesabindan once yapilir.
Eksik kare: elin 21 dugumunun xyz degeri sifir. Guven kanali el dugumlerinde zaten sifirdir.
Kayip elli video: karelerin %20 inden fazlasinda el sifir. Bu kumede 133 test videosu var.
Seed=42, batch=32, 50 epoch. Diskteki npy ve onceki agirliklara yazilmaz.

| Yontem | Top-1 (%) | Top-5 (%) | Makro F1 | Parametre | Boyut (MB) | CPU (ms) | Kayip el hata (%) | Diger hata (%) | Epoch | Val Top-1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Adim 2 J+B+M (0,0,0) | 91.42 | 99.40 | 0.9145 | 220190 | 0.847 | 2.94 | 12.78 | 7.07 | 23 | 96.11 |
| Yontem A bel hizasi | 93.61 | 99.40 | 0.9362 | 220190 | 0.840 | 4.30 | 6.77 | 6.25 | 31 | 96.62 |
| Yontem B ara hareket | 93.21 | 99.60 | 0.9311 | 220190 | 0.847 | 3.11 | 6.77 | 6.79 | 31 | 97.63 |

Kaydedilen agirlik: Yontem B ara hareket (daha yuksek val Top-1).
Kayip elli hata, Adim 2'ye gore: -6.01 puan.
