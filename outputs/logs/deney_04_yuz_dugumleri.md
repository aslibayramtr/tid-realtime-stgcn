# Deney 04 — Secici Yuz Dugumleri (V=56)

El duzeltmesi Adim 3 Yontem A (bel hizasi). Boylece Adim 3 test skoru %93.61 ile tek fark 10 yuz dugumudur.
Yontem B ara hareket, uzun kesintide zaten bel hizasina duser; bu deney yuz etkisini A uzerinden olcer.
Yuz noktalari data/processed/cache_v56 altina yazildi. keypoints_v46 dosyalarina yazilmaz.
Omuz hizalama medyan MAE=0.0050. Yuz gorunen kare orani=1.000.
Dugumler: 46 sag kas, 47 sol kas, 48 sag goz, 49 sol goz, 50 burun, 51 agiz sag, 52 agiz sol, 53 ust dudak, 54 alt dudak, 55 cene.

## Adim 3 kalan hatalar

Yontem A test hatasi 501 videoda yaklasik 32 (%93.61). O model ayri kaydedilmedi.
Kayitli Yontem B agirligi yeniden olculdu: Top-1 93.21%, hatali video 34.
Bunlarin 3 tanesi mimik/bakis cifti (gormek/bakmak, evet/hayir veya iyi/kotu). Oran %8.8.

- anne -> ben: 3
- biz -> iyi: 3
- kim -> bakmak: 3
- kim -> evet: 2
- neden -> yardim: 2
- yapmak -> ev: 2
- yarin -> icmek: 2
- yemek -> dun: 2
- ben -> baba: 1
- ben -> kotu: 1
- biz -> ben: 1
- biz -> yarin: 1

## Ilerleme

| Asama | Top-1 (%) | Top-5 (%) | Makro F1 | CPU (ms) | Parametre | Boyut (MB) |
|---|---:|---:|---:|---:|---:|---:|
| STGCN_V46 Joint | 68.46 | 97.41 | 0.6773 | 4.15 |  |  |
| Adim 1 BiGRU Joint V=46 | 88.02 | 99.20 | 0.8810 | 2.74 |  |  |
| Adim 2 BiGRU J+B+M V=46 | 91.42 | 99.40 | 0.9145 | 2.94 |  |  |
| Adim 3 Bel hizasi V=46 | 93.61 | 99.40 | 0.9362 | 4.30 |  |  |
| Adim 3 Yontem B | 93.21 | 99.60 | 0.9311 | 3.11 | 220190 | 0.847 |
| Adim 4 V=56 bel hizasi + yuz | 95.41 | 99.20 | 0.9537 | 3.22 | 232990 | 0.896 |

V=56 hatali video 23, mimik cifti 5 (%21.7).
En iyi epoch 35, val Top-1 95.09%.
Adim 3 A skoruna gore Top-1 +1.80 puan.

## Karar

10 yuz dugumu eklenir. Test Top-1 artisi canli sistemdeki ek maliyeti karsilar; V=56, bel hizasi el duzeltmesi ve J+B+M ile secilen modeldir.

V=56 kalan karisikliklar:

- neden -> yapmak: 3
- yapmak -> arkadas: 3
- kim -> bakmak: 2
- nasil -> hayir: 2
- yemek -> ev: 2
- biz -> baba: 1
- biz -> hayir: 1
- evet -> kim: 1
- gormek -> kim: 1
- hoscakal -> gormek: 1
- hoscakal -> icmek: 1
- iyi -> nasil: 1
