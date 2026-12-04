# Deney 05 — V=56 Ana Model Dogrulamasi

Hipotez: ayni BiGRU govdesinde 10 yuz dugumu (V=46 bel hizasi -> V=56) ile kemik/hareket kanallari (Joint -> J+B+M) ayri katkidir.
Deney 04 agirligi ve cache_v56 yalniz okundu. Joint ablazyonu yeni bir agirliga yazildi.

Yeniden olcum J+B+M: Top-1 95.41%, Top-5 99.20%, F1 0.9537, CPU 2.74 ms, hata 23.
Yayimlanan referans: Top-1 95.41, Top-5 99.20, F1 0.9537, CPU 3.22 ms, hata 23.
Siniflandirma metrikleri referansla uyumlu.

Yuz dugumu katkisi (V=56 J+B+M eksi V=46 bel hizasi %93.61): +1.80 puan.
Kanal katkisi (ayni V=56 ve bel hizasinda J+B+M eksi Joint): +8.38 puan.
Hedef ciftler J+B+M: neden->yapmak 3, yapmak->arkadas 3.
Hedef ciftler Joint: neden->yapmak 1, yapmak->arkadas 2.

Ayni V=56 giriste Joint %87.03 kaldi; yuz dugumleri eklem kanalina tek basina eklenince V=46 Joint skorunu (%88.02) gecmedi.
Kazanc J+B+M ile birlikte ortaya cikiyor. Bu yuzden rapor omurgasi BiGRU J+B+M V=56 olarak kalir.
CPU suresi ayni olcum duzeniyle yeniden alindi; siniflandirma metrikleri yayimlanan degerle ayni, milisaniye olcumu calistirmalar arasinda degisebilir.

| Model | Kaynak | V | Top-1 | Top-5 | Makro F1 | CPU (ms) | Parametre | Hata |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| BiGRU Joint | adim 1 raporu | 46 | 88.02 | 99.20 | 0.8810 | 2.74 | 184862 | 60 |
| BiGRU J+B+M | adim 2 raporu | 46 | 91.42 | 99.40 | 0.9145 | 2.94 | 220190 | 43 |
| BiGRU J+B+M + bel hizasi | adim 3 raporu | 46 | 93.61 | 99.40 | 0.9362 | 4.30 | 220190 | 32 |
| BiGRU J+B+M + bel + yuz | deney 04 agirligi, yeniden olcum | 56 | 95.41 | 99.20 | 0.9537 | 2.74 | 232990 | 23 |
| BiGRU Joint + bel + yuz | deney 05 egitimi | 56 | 87.03 | 99.60 | 0.8691 | 2.95 | 189982 | 65 |
