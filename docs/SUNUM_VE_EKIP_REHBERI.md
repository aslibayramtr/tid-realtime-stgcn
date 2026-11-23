# KNCO-1027 — Gerçek Zamanlı TİD Tahmini ve Seslendirme Sistemi
## Teknik Çalışma, Takım Oryantasyon ve CEN401-Ö7 Danışman Sunum Rehberi

**Proje:** Bilgisayar Kamerası Üzerinden Gerçek Zamanlı Türk İşaret Dili (TİD) Tahmini ve Seslendirmesi Yapan Yapay Zeka Tabanlı Masaüstü Sistemi  
**Takım:** KNCO-1027 — Sena Kamiloğlu & Aslı Bayram  
**Danışman:** Dr. Öğr. Üyesi Kevser Nur Çoğalmış  

---

## 1. Büyük Resim: Uçtan Uca Veri Akışı (Takım Arkadaşı Özeti)

Bu bölüm, sisteme ham bir işaret dili videosunun (`*_color.mp4`) girip ST-GCN (Spatio-Temporal Graph Convolutional Network) modelinin doğrudan beslenebileceği **`(4, 64, 46, 1)`** boyutlu `float32` tensöre dönüşene kadar geçirdiği 7 aşamayı özetler.

### 1.1. Adım Adım Veri Boru Hattı (Pipeline Şeması)

```text
[1. Ham Video]       data/raw/AUTSL/{train,val,test}/signerX_sampleY_color.mp4
       │             (512x512 çözünürlük, 30 FPS, ~37–91 kare arası değişken uzunluk, RGB)
       ▼
[2. Sınıf Filtresi]  outputs/prototype_classes.txt (30 çekirdek TİD sınıfı)
       │             226 sınıflı AUTSL içinden yalnızca seçilen 30 ClassId'ye ait 4.829 video süzülür.
       ▼
[3. MediaPipe]       MediaPipe Holistic (543 ham nokta -> 46 düğüme anatomik budama)
       │             Her karede: 21 Sol El + 21 Sağ El + 2 Omuz + 2 Dirsek = 46 Düğüm (x, y, z, conf).
       │             *Kural:* Karede Pose (omuzlar) hiç algılanmadıysa o kare atlanır.
       ▼
[4. Ham Paketleme]   pack_raw_frame() -> (T_in, 46, 4)
       │             Karede görünmeyen (None) el varsa 21 noktası geçici olarak NaN/0 ve l_vis/r_vis=False
       │             olarak işaretlenir; omuz ve dirsek koordinatları korunur.
       ▼
[5. Uzamsal Norm.]   normalize_frame() -> Omuz Merkezleme & Ölçekleme + Sonradan Maskeleme
       │             1) Orijin = İki omuzun orta noktası: center = 0.5 * (L_shoulder + R_shoulder)
       │             2) Ölçek  = Omuzlar arası Öklid mesafesi: width = ||R_shoulder - L_shoulder||_2
       │             3) Dönüşüm: xyz_norm = (xyz - center) / width
       │             4) Maskeleme (NORMALİZASYON SONRASI!): Görünmeyen elin yalnız kendi 21 düğümü
       │                (Sol: 0..20, Sağ: 21..41) 0.0 yapılır. Omuz ve dirsekler (42..45) asla sıfırlanmaz.
       ▼
[6. Zamansal Örnek.] resample_temporal() -> (64, 46, 4)
       │             Değişken kare sayısı (T_in), np.linspace(0, T_in - 1, 64) ve lineer interpolasyonla
       │             hareketin başı, ortası ve sonu korunarak sabit T = 64 kareye getirilir.
       ▼
[7. Tensör & Kayıt]  to_ctvm() -> (C=4, T=64, V=46, M=1) float32 -> .npy
                     data/processed/keypoints_v46/{split}/{stem}.npy olarak diske kaydedilir.
```

### 1.2. Klasör Yapısı ve Sorumluluklar (Tek Cümlelik Özet)

- **`src/`**: Çizge topolojisi (`topology_46.py`) ve iskelet normalizasyonu (`normalizer.py`) gibi hem eğitimde hem de gerçek zamanlı kamera çıkarımında ortak kullanılacak çekirdek Python modüllerini barındırır.
- **`scripts/`**: Veri seti bütünlük kontrolü (`01_veri_kontrol.py`) ve toplu MediaPipe öznitelik çıkarımı (`02_extract_keypoints.py`) gibi sıralı çalıştırılan komut satırı (CLI) boru hattı betiklerini içerir.
- **`data/`**: `data/raw/AUTSL/` altında orijinal MP4 videoları ve etiket CSV'lerini, `data/processed/keypoints_v46/` altında ise modele hazır `(4, 64, 46, 1)` boyutlu `.npy` tensör dosyalarını tutar.
- **`outputs/`**: Veri doğrulama tablolarını (`sinif_ozet.csv`, `etiket_ozet.csv`), 30 sınıflık prototip listesini (`prototype_classes.txt`) ve çıkarım kalite raporlarını (`logs/extract_report.md`) saklar.
- **`docs/`**: Projenin veri envanteri, literatür dayanakları, mimari kararları ve toplantı/oryantasyon rehberlerini (`ON_CALISMA_VERI_VE_MIMARI_ANALIZ_RAPORU.md`, `SUNUM_VE_EKIP_REHBERI.md`) içerir.

---

## 2. Dosya Dosya ve Fonksiyon Fonksiyon Kod Çözümlemesi

### 2.1. `scripts/01_veri_kontrol.py`

**Dosyanın Amacı:**  
`data/raw/AUTSL` altındaki ham video arşivi ile `train.csv`, `val.csv`, `test.csv` ve `SignList_ClassId_TR_EN.csv` dosyalarının birebir örtüştüğünü, işaretçiden bağımsız (signer-independent) ayrımın sızıntısız korunduğunu doğrulamak ve 30 sınıflık prototip alt kümesini dışa aktarmaktır.

#### Sabitler ve Veri Yapıları
- `SPLITS = ("train", "val", "test")`: Veri setinin üç ayrımı.
- `SIGNLIST_CANDIDATES`: Sınıf sözlüğü için olası dosya adları (`SignList_ClassId_TR_EN.csv` vb.).
- `ALT_LABEL_NAMES`: Alternatif etiket dosya adları (bilgi amaçlı kontrol edilir).
- `@dataclass class SplitReport`: Bir split'in CSV satır sayısını (`n_csv_rows`), diskteki MP4 sayısını (`n_videos_disk`), eksik/fazla dosyaları (`missing_on_disk`, `extra_on_disk`), benzersiz sınıf sayısını (`n_classes`), işaretçi listesini (`signers`) ve sınıf başına örnek dağılımını (`class_counts: Counter`) tutan veri yapısı.

#### Fonksiyonlar ve Kritik Mantık
1. **`find_project_root(explicit: Optional[str] = None) -> Path`**
   - **Girdi/Çıktı:** Opsiyonel dizin yolu (`str`) $\rightarrow$ Proje kök `Path` nesnesi.
   - **Mantık:** Betik nereden çalıştırılırsa çalıştırılsın `Path(__file__).resolve().parent.parent` üzerinden `data/raw/AUTSL` klasörünü bularak kök dizini otomatik tespit eder.
2. **`read_split_csv(path: Path) -> List[Tuple[str, int]]`**
   - **Girdi/Çıktı:** CSV dosya yolu $\rightarrow$ `[(dosya_adi, class_id), ...]` listesi.
   - **Kritik Satırlar (Satır 88–107):** AUTSL'deki `train.csv`, `val.csv`, `test.csv` dosyalarında başlık (header) satırı yoktur (`signer0_sample1_color.mp4,41`). Kod `utf-8-sig` (BOM korumalı) ile dosyayı okur; ilk satırda ikinci sütun sayı değilse (`not cid_raw.lstrip("-").isdigit()`) başlık kabul edip atlar, sayı ise veri satırı olarak kaydeder. `int(float(cid_raw))` dönüşümü ile `"41.0"` gibi olası float yazımlarını da güvenle tamsayıya çevirir.
3. **`load_signlist(path: Path) -> Dict[int, Dict[str, str]]`**
   - **Girdi/Çıktı:** `SignList_ClassId_TR_EN.csv` yolu $\rightarrow$ `{class_id: {"TR": "...", "EN": "..."}}` sözlüğü.
   - **Kritik Satırlar (Satır 117–167):** `csv.Sniffer().sniff()` ile ayırıcı karakteri (virgül, noktalı virgül, sekme) otomatik algılar. Sütun adlarını büyük/küçük harf duyarsız eşleştirir (`ClassId`, `TR`, `EN`).
4. **`analyze_split(autsl_dir: Path, split: str) -> SplitReport`**
   - **Girdi/Çıktı:** AUTSL dizini ve split adı $\rightarrow$ `SplitReport`.
   - **Kritik Satırlar (Satır 193–203):**
     - `Counter(cid for _, cid in report.rows)` ile her sınıftan kaç örnek olduğu sayılır.
     - `fn.split("_")[0]` ile dosya adından (`signer0_sample1_color.mp4` $\rightarrow$ `signer0`) işaretçi kimliği çekilir.
     - Küme farkı (`csv_names - disk` ve `disk - csv_names`) ile CSV'de yazılıp diskte olmayan veya diskte olup etiketi olmayan videolar $O(N)$ karmaşıklıkta bulunur.
5. **`probe_videos(paths: Sequence[Path], limit: int = 20) -> List[dict]`**
   - `--probe` bayrağı verildiğinde OpenCV (`cv2.VideoCapture`) ile rastgele videoları açıp çözünürlük (`512x512`), FPS (`30.0`), kare sayısı ve ilk karenin okunabilirliğini (`cap.read()`) test eder.
6. **`build_matched_rows(...)` ve `export_csv(...)`**
   - Tüm split'lerdeki videoları Türkçe/İngilizce karşılıkları ve işaretçi bilgisiyle birleştirip `outputs/etiket_ozet.csv` (36.302 satır) olarak yazar.
7. **`main()` İçindeki Signer-Independent Kontrolü ve 30 Prototip Sınıfın Seçimi (Satır 380–582)**
   - **Signer-Independent Doğrulama (Satır 381–391):** `all_signers["train"] & all_signers["val"]` gibi ikili küme kesişimlerine bakılır. Üç kesişim de boş küme (`∅`) çıkar; yani eğitimde görülen hiçbir kişi doğrulama veya test setinde yer almaz.
   - **30 Prototip Sınıfın (`PROTO_IDS`) Seçim Ölçütü (Satır 543–581):** 226 sınıf içinden rastgele seçim yapılmamıştır. Üç temel mühendislik ölçütüne göre seçilen 30 sınıf `PROTO_IDS` listesine sabitlenmiştir:
     1. **Kural Tabanlı Gramer Motoruyla Cümle Kurabilme:** Anlamlı Türkçe diyaloglar oluşturacak 8 semantik kategori dengelenmiştir: *Nezaket* (`selam`, `hoscakal`, `tesekkur`, `evet`, `hayir`, `ozur_dilemek`), *Kişi/Zamir* (`ben`, `sen`, `biz`, `anne`, `baba`, `arkadas`), *Soru* (`kim`, `nasil`, `nerede`, `neden`), *Eylem* (`yapmak`, `yemek`, `icmek`, `bakmak`, `gormek`, `beklemek`, `yardim`), *Yer* (`ev`, `okul`), *Durum* (`iyi`, `kotu`), *Zaman* (`yarin`, `dun`) ve *Nesne* (`cay`).
     2. **Sınıf Dengesi ve Örnek Yeterliliği:** Seçilen 30 sınıfın her birinde en az **151**, en fazla **164** video vardır (toplam **4.829** video).
     3. **Literatür Uyumu:** Boru hattını tam veri setine (36.302 video) ölçeklemeden önce kontrollü bir alt kümede doğrulamak literatürdeki (örn. OpenHands AUTSL100) standart prototipleme yaklaşımıdır.

---

### 2.2. `src/graph/topology_46.py`

**Dosyanın Amacı:**  
MediaPipe Holistic'in 543 noktasından budanan **46 düğümlü ($V=46$)** iskelet çizgesinin düğüm indeks haritasını, **59 anatomik kenarını** ve ST-GCN katmanlarında kullanılacak simetrik derece-normalize komşuluk matrisini ($\hat{A}$) tanımlamaktır.

#### Sabitler ve Düğüm İndeks Haritası ($V = 46$)
- `NUM_NODES = 46`
- **Düğüm Haritası (`0` – `45`):**
  - **`0–20` (21 düğüm): Sol El** (`_LEFT_OFFSET = 0`, `LEFT_WRIST = 0`). MediaPipe `left_hand_landmarks` `0..20` sırasıyla birebir eşleşir.
  - **`21–41` (21 düğüm): Sağ El** (`_RIGHT_OFFSET = 21`, `RIGHT_WRIST = 21`). MediaPipe `right_hand_landmarks` `0..20` indekslerine `+21` ofset eklenerek yerleştirilir.
  - **`42`: Sol Omuz** (`LEFT_SHOULDER = 42` $\leftarrow$ MediaPipe Pose landmark `11`).
  - **`43`: Sağ Omuz** (`RIGHT_SHOULDER = 43` $\leftarrow$ MediaPipe Pose landmark `12`).
  - **`44`: Sol Dirsek** (`LEFT_ELBOW = 44` $\leftarrow$ MediaPipe Pose landmark `13`).
  - **`45`: Sağ Dirsek** (`RIGHT_ELBOW = 45` $\leftarrow$ MediaPipe Pose landmark `14`).
- `NODE_NAMES`: Görselleştirme ve hata ayıklama için 46 düğümün okunabilir isim listesi (`L_hand_0` ... `R_elbow`).

#### 59 Anatomik Kenarın Kurulumu
Toplam **59 yönsüz (undirected) kenar** üç bileşenden oluşur:
1. **`_HAND_BONE_EDGES` (Tek elde 23 kenar $\times$ 2 el = 46 kenar):**
   - Bilekten (`0`) başlayarak 5 parmağın her birindeki 4'er kemik segmenti ($5 \times 4 = 20$ kenar): Başparmak (`0-1-2-3-4`), İşaret (`0-5-6-7-8`), Orta (`0-9-10-11-12`), Yüzük (`0-13-14-15-16`), Serçe (`0-17-18-19-20`).
   - Avuç içi rijitliğini sağlayan MCP (tarak kemiği eklemleri) zinciri (3 kenar): `(5, 9)`, `(9, 13)`, `(13, 17)`.
2. **`_FINGERTIP_EDGES` (Tek elde 4 kenar $\times$ 2 el = 8 kenar):**
   - Ardışık parmak uçlarını birbirine bağlayan kenarlar: `(4, 8)`, `(8, 12)`, `(12, 16)`, `(16, 20)`.
   - *Neden eklendi?* TİD'de parmakların birbirine değmesi/açılması (el şekli / handshape) çok kritiktir. Normalde iki parmak ucu çizgede 8 adım uzaklıktadır ($4 \rightarrow 3 \rightarrow 2 \rightarrow 1 \rightarrow 0 \rightarrow 5 \rightarrow 6 \rightarrow 7 \rightarrow 8$). Bu kestirme kenarlar (`ozdemir_hand_2024` literatür dayanağıyla) tek bir GCN katmanında parmak uçlarının doğrudan mesajlaşmasını sağlar.
3. **`_ARM_EDGES` (Üst gövde ve kol zinciri = 5 kenar):**
   - Sol kol: `(0, 44)` (Sol Bilek–Sol Dirsek), `(44, 42)` (Sol Dirsek–Sol Omuz).
   - Sağ kol: `(21, 45)` (Sağ Bilek–Sağ Dirsek), `(45, 43)` (Sağ Dirsek–Sağ Omuz).
   - Gövde köprüsü: `(42, 43)` (Sol Omuz–Sağ Omuz). İki el arasındaki göreli konum bilgisinin çizge üzerinde akmasını sağlayan ana köprüdür.
   - **Toplam:** $23 + 4$ (Sol El) $+ 23 + 4$ (Sağ El) $+ 5$ (Kollar ve Omuz Köprüsü) $= \mathbf{59}$ kenar.

#### Fonksiyonlar ve Matematiksel Karşılıkları
1. **`_offset_edges(edges, offset) -> List[Tuple[int, int]]`**: Lokal el kenarlarına (`0..20`) sol el için `+0`, sağ el için `+21` ekleyerek global düğüm indekslerine taşır.
2. **`build_edge_list() -> List[Tuple[int, int]]`**: 59 kenarın `(u, v)` çiftlerini liste olarak döndürür.
3. **`build_adjacency(num_nodes: int = 46) -> np.ndarray`**:
   - `(46, 46)` boyutunda sıfır matrisi oluşturur. `build_edge_list()` içindeki her `(u, v)` kenarı için hem `a[u, v] = 1.0` hem de `a[v, u] = 1.0` ataması yaparak simetrik, diyagonali `0` olan komşuluk matrisi $A$'yı üretir (matristeki toplam `1.0` sayısı $59 \times 2 = 118$'dir).
4. **`normalize_adjacency(a: np.ndarray) -> np.ndarray`** ve **`get_normalized_adjacency()`**:
   - **Matematiksel Formül (Kipf & Welling GCN / Yan et al. ST-GCN):**
     $$\hat{A} = \tilde{D}^{-1/2} (A + I) \tilde{D}^{-1/2} = \tilde{D}^{-1/2} \tilde{A} \tilde{D}^{-1/2}$$
   - **Kod Karşılığı (Satır 132–140):**
     - `a_tilde = a + np.eye(a.shape[0], dtype=np.float32)` $\rightarrow$ $\tilde{A} = A + I$
     - `degree = np.sum(a_tilde, axis=1)` $\rightarrow$ Her düğümün öz-döngü dahil derecesi $\tilde{D}_{ii} = \sum_j \tilde{A}_{ij}$
     - `d_inv_sqrt[nonzero] = 1.0 / np.sqrt(degree[nonzero])` $\rightarrow$ $\tilde{D}_{ii}^{-1/2}$ (İzole düğüm olursa sıfıra bölmeyi önlemek için `nonzero = degree > 0` maskesi vardır).
     - `a_hat = d_mat @ a_tilde @ d_mat` $\rightarrow$ $\hat{A}_{ij} = \frac{\tilde{A}_{ij}}{\sqrt{\tilde{d}_i \tilde{d}_j}}$
   - **Neden Öz-Döngü ($A + I$) Yapıyoruz?**  
     GCN katmanında öznitelik güncellemesi $H^{(l+1)} = \sigma(\hat{A} H^{(l)} W^{(l)})$ şeklinde yapılır. Eğer $A$'nın diyagonali `0` kalırsa, bir düğümün yeni özniteliği hesaplanırken **yalnızca komşularının** öznitelikleri toplanır, düğümün **kendi mevcut koordinat bilgisi** kaybolur. $+I$ eklemek, her düğümün kendi bilgisini de bir sonraki katmana taşımasını sağlar.
   - **Neden Simetrik Derece Normalizasyonu ($\tilde{D}^{-1/2} \tilde{A} \tilde{D}^{-1/2}$) Yapıyoruz?**  
     Çizgemizde düğüm dereceleri aynı değildir: Örneğin **Bilek (`0`)** düğümünün 5 parmak kökü + 1 dirsek + 1 öz-döngü olmak üzere toplam derecesi **7** iken, **Dirsek (`44`)** düğümünün derecesi (bilek + omuz + öz-döngü) **3**'tür. Normalizasyon yapılmazsa, matris çarpımında yüksek dereceli düğümlerin (bilek gibi) öznitelik toplamları büyürken düşük dereceli düğümlerinki küçük kalır; bu da derin katmanlarda **gradyan patlamasına (exploding gradients)** veya öznitelik ölçeğinin bozulmasına yol açar. $\frac{1}{\sqrt{\tilde{d}_i \tilde{d}_j}}$ ile bölmek, mesaj geçişini (message passing) ağırlıklı ortalamaya dönüştürür ve $\hat{A}$ matrisinin spektral yarıçapını (en büyük özdeğerini) $\le 1$ seviyesinde tutarak eğitimi kararlı hale getirir.

---

### 2.3. `src/data_prep/normalizer.py`

**Dosyanın Amacı:**  
Ham MediaPipe koordinatlarını kameraya olan uzaklıktan, kişinin kadrajdaki konumundan, vücut iriliğinden ve video süresinden (FPS/hız farklarından) bağımsız hale getirerek standart `(4, 64, 46, 1)` `float32` tensörüne dönüştürmektir.

#### Sabitler
- `TARGET_T = 64`: Sabit zamansal pencere uzunluğu.
- `NUM_CHANNELS = 4`: $(x, y, z, \text{confidence})$.
- `NUM_PERSONS = 1`: Tek işaretçi ($M=1$).
- `LEFT_HAND_SLICE = slice(0, 21)`, `RIGHT_HAND_SLICE = slice(21, 42)`
- `LEFT_MASK_NODES = tuple(range(0, 21))`, `RIGHT_MASK_NODES = tuple(range(21, 42))`
- `_EPS = 1e-6`: Sıfıra bölme ve kayan nokta karşılaştırma eşiği.

#### Fonksiyonlar ve Kritik Mantık

1. **`shoulder_center_and_width(frame_xyz: np.ndarray) -> Tuple[np.ndarray, float]`**
   - **Girdi/Çıktı:** Tek kare koordinatları `(46, C)` $\rightarrow$ `(center: (3,), width: float)`.
   - **Matematik (Satır 51–57):**
     - Sol omuz $\mathbf{p}_{42} = (x_{42}, y_{42}, z_{42})$ ve sağ omuz $\mathbf{p}_{43} = (x_{43}, y_{43}, z_{43})$ alınır.
     - **Omuz Orta Noktası (Yeni Orijin):**
       $$\mathbf{c} = \frac{\mathbf{p}_{42} + \mathbf{p}_{43}}{2}$$
     - **Omuz Genişliği (Ölçek Faktörü):**
       $$w = \|\mathbf{p}_{43} - \mathbf{p}_{42}\|_2 = \sqrt{(x_{43}-x_{42})^2 + (y_{43}-y_{42})^2 + (z_{43}-z_{42})^2}$$
     - **Sıfıra Bölme Koruması (Satır 55–56):** `if width < _EPS: width = 1.0`. Eğer bozuk bir karede iki omuz üst üste çakışırsa ($w < 10^{-6}$), sıfıra bölünüp `inf`/`NaN` üretmemesi için ölçek `1.0` kabul edilir.

2. **`normalize_frame(frame_xyz, left_visible=True, right_visible=True) -> np.ndarray`**
   - **Girdi/Çıktı:** `(46, 3)` veya `(46, 4)` tek kare + el görünürlük bayrakları $\rightarrow$ `(46, 4)` `float32`.
   - **Matematik ve İşlem Sırası (Satır 79–90):**
     1. Önce tüm 46 düğüm merkezlenir ve ölçeklenir:
        $$\tilde{\mathbf{p}}_i = \frac{\mathbf{p}_i - \mathbf{c}}{w}, \quad \forall i \in \{0, \dots, 45\}$$
        Bu işlemden sonra sol ve sağ omuzlar orijine göre yaklaşık $(-0.5, 0, 0)$ ve $(+0.5, 0, 0)$ noktalarına oturur; tüm eklemler "omuz genişliği birimi" cinsinden ifade edilir.
     2. **Neden Görünmeyen Eller Normalizasyon SONRASINDA Maskelenir? (Satır 82–87):**
        Eğer görünmeyen bir elin koordinatlarını normalizasyondan **önce** `(0, 0, 0)` yapsaydık, `xyz = (xyz - center) / width` formülü o `(0, 0, 0)` noktasını $\frac{0 - \mathbf{c}}{w} = -\frac{\mathbf{c}}{w}$ değerine kaydıracaktı! Yani görünmeyen el aslında "sıfır/etkisiz" olmak yerine, kişinin ekranda durduğu yere bağlı olarak **sahte ve hareketli bir koordinata** (omuzların sol üst köşesine doğru bir yere) ışınlanmış olacaktı. Normalizasyon **sonrasında** `0.0` atadığımızda ise maskelenen düğümler tam olarak yeni koordinat sisteminin merkezinde (`0.0, 0.0, 0.0`) ve `confidence = 0.0` ile sabit, ölü (dead/padded) düğüm olarak kalır.
     3. **Neden Yalnızca El İndeksleri (`0–41`) Sıfırlanır da Omuz/Dirsekler (`42–45`) Korunur?**
        Bir işaret sırasında kişinin sol eli kadrajdan aşağı inmiş (`left_visible = False`) olabilir; ancak kişinin **sol omzu (`42`) ve sol dirseği (`44`)** hala kadrajda ve MediaPipe Pose tarafından yüksek güvenle takip edilmektedir. Üstelik dirseğin duruş açısı bile elin aşağıda olduğuna dair ipucu taşır ve omuzlar koordinat sisteminin referansıdır. Bu yüzden `LEFT_MASK_NODES = range(0, 21)` ve `RIGHT_MASK_NODES = range(21, 42)` kullanılarak yalnızca kayıp elin 21 noktası sıfırlanır; gövde/kol iskeleti (`42..45`) korunur.

3. **`resample_temporal(seq: np.ndarray, target_t: int = 64) -> np.ndarray`**
   - **Girdi/Çıktı:** `(T_in, 46, 4)` $\rightarrow$ `(64, 46, 4)` `float32`.
   - **Matematik (Satır 105–120):**
     - `t_in == 0` ise sıfır tensörü, `t_in == 64` ise kopyasını, `t_in == 1` ise tek karenin 64 kez tekrarını döndürür.
     - Diğer tüm durumlarda (`t_in` ister 38 kare olsun ister 90 kare):
       - `src_idx = np.linspace(0, t_in - 1, num=64)` ile $[0, T_{in}-1]$ aralığında eşit aralıklı 64 adet ondalıklı zaman indeksi üretilir.
       - Her $t \in [0, 63]$ için alt komşu kare $k_{\text{low}} = \lfloor \text{src\_idx}[t] \rfloor$, üst komşu kare $k_{\text{high}} = \min(k_{\text{low}} + 1, T_{in} - 1)$ ve ağırlık $w = \text{src\_idx}[t] - k_{\text{low}}$ hesaplanır.
       - Lineer interpolasyon uygulanır:
         $$\text{out}[t] = (1 - w) \cdot \text{seq}[k_{\text{low}}] + w \cdot \text{seq}[k_{\text{high}}]$$
       - Bu sayede kırpma (cropping) yapılmaz; işaretin başı, tepe noktası ve bitişi hiçbir kare kaybı olmadan 64 kareye homojen biçimde yayılır veya sıkıştırılır.

4. **`to_ctvm(seq_tvc: np.ndarray) -> np.ndarray` ve 4 Kanalın Anlamı**
   - **Girdi/Çıktı:** `(64, 46, 4)` $\rightarrow$ `(4, 64, 46, 1)` `float32`.
   - **Kod:** `np.transpose(seq, (2, 0, 1))[..., None]` ile eksenler `(T, V, C)`'den ST-GCN standardı olan `(C, T, V, M)` sırasına çevrilir.
   - **`(4, 64, 46, 1)` Boyutundaki 4 Kanal (`C=4`) Neyi Temsil Eder?**
     - **Kanal 0 (`x`):** Omuz orta noktasına göre normalize edilmiş yatay konum.
     - **Kanal 1 (`y`):** Omuz orta noktasına göre normalize edilmiş dikey konum.
     - **Kanal 2 (`z`):** Omuz genişliğine göre ölçeklenmiş bağıl derinlik (kameraya yakınlık).
     - **Kanal 3 (`confidence / visibility`):** Düğümün güven/görünürlük skoru $[0.0, 1.0]$. El görünürken `1.0` (omuz/dirseklerde MediaPipe Pose `visibility` değeri), el kadraj dışındayken/algılanamadığında ise `0.0`'dır. ST-GCN bu 4. kanalı görerek `(0, 0, 0)` koordinatının "gerçekten iki omuzun tam ortasında duran bir el" mi yoksa "maskelenmiş/görünmeyen bir el" (`conf=0.0`) mi olduğunu ayırt eder!

5. **`_infer_hand_visibility(kp, hand_slice) -> np.ndarray`**
   - Dışarıdan `left_visible`/`right_visible` dizisi verilmediğinde, ilgili 21 el noktasında `NaN`/`inf` olup olmadığına (`np.isfinite`) ve 4. kanaldaki ortalama güven skorunun `_EPS`'ten büyük olup olmadığına bakarak görünürlüğü otomatik çıkarır.

6. **`pack_raw_frame(...) -> Tuple[np.ndarray, bool, bool]`**
   - MediaPipe çıktılarından gelen ham listeleri tek bir `(46, 4)` NumPy dizisinde birleştirir. El `None` ise ilgili dilime `np.nan` yazar ve görünürlük bayrağını `False` döndürür.

7. **`normalize_sequence(...) -> np.ndarray`**
   - Yukarıdaki tüm adımları birleştiren ana sarmalayıcı (pipeline) fonksiyondur: Kare kare `normalize_frame` çağırır $\rightarrow$ `np.stack` ile `(T_in, 46, 4)` yapar $\rightarrow$ `resample_temporal` ile `(64, 46, 4)`'e çeker $\rightarrow$ `to_ctvm` ile `(4, 64, 46, 1)` döndürür.

---

### 2.4. `scripts/02_extract_keypoints.py`

**Dosyanın Amacı:**  
30 prototip sınıfa ait videoları `train`, `val`, `test` ayrımlarında okuyup MediaPipe Holistic ve `normalizer.py` üzerinden geçirerek `.npy` dosyalarını üretmek ve veri kalitesi raporunu (`outputs/logs/extract_report.md`) oluşturmaktır.

#### Fonksiyonlar ve Kritik Mantık
1. **`load_prototype_ids(path: Path) -> List[int]`**
   - `outputs/prototype_classes.txt` dosyasındaki 30 sınıf ID'sini okur.
2. **`filter_rows(rows, class_ids: Set[int], limit: Optional[int])`**
   - **30 Sınıf Filtresi ve `--limit` Bayrağı (Satır 104–112):**
     - `train.csv` (28.142 satır), `val.csv` (4.418 satır) ve `test.csv` (3.742 satır) okunur.
     - `[(fn, cid) for fn, cid in rows if cid in class_ids]` satırıyla yalnızca 30 prototip sınıfa ait satırlar süzülür (`train`: 3.737, `val`: 591, `test`: 501 $\rightarrow$ toplam 4.829 video).
     - Eğer komut satırından `--limit N` verilmişse (`filtered[:limit]`), **her split için ayrı ayrı** yalnızca ilk $N$ videoyu alır. Bu bayrak tam çıkarım (4.829 video) öncesinde boru hattını 10–50 videoluk hızlı duman testiyle (smoke test) doğrulamak için tasarlanmıştır.
3. **MediaPipe Holistic Parametreleri (Satır 284–292):**
   ```python
   mp_holistic.Holistic(
       static_image_mode=False,        # Video akışı: önceki kareden izleme (tracking) yapar, hızı artırır
       model_complexity=1,             # 0/1/2 arasında hız ve doğruluk dengesi (orta karmaşıklık)
       smooth_landmarks=True,          # Kareler arası titremeyi (jitter) zamansal filtreyle yumuşatır
       enable_segmentation=False,      # Arka plan maskesi kapalı (gereksiz CPU/GPU yükü önlenir)
       refine_face_landmarks=False,    # Yüz/göz bebekleri detaylandırması kapalı (yüz kullanılmıyor)
       min_detection_confidence=0.5,   # İlk tespitte minimum güven eşiği
       min_tracking_confidence=0.5,    # Kareler arası takipte minimum güven eşiği
   )
   ```
4. **`extract_video_keypoints(video_path: Path, holistic)`**
   - Videoyu kare kare okur (`cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)`).
   - **Kritik Satır (Satır 146–148):** `if results.pose_landmarks is None: continue`. Eğer bir karede omuzlar (Pose) bile bulunamadıysa merkezleme yapılamayacağı için o kare atlanır. Videonun hiçbir karesinde Pose çıkmazsa `"pose_yok_veya_bos"` hatasıyla video elenir.
   - Pose içinden yalnızca `11, 12, 13, 14` (sol/sağ omuz ve dirsek) indekslerini alır; el landmarklarında ise MediaPipe el düğümlerine ayrı bir `visibility` vermediği için el algılanmışsa `conf = 1.0`, algılanmamışsa (`None`) `l_vis / r_vis = False` olarak `pack_raw_frame`'e iletir.
5. **`.npy` Kayıt Yapısı ve Şekil Kontrolü (Satır 309–340):**
   - Çıktı yolu: `data/processed/keypoints_v46/{split}/{stem}.npy` (örneğin `data/processed/keypoints_v46/train/signer0_sample27_color.npy`).
   - Kaydetmeden hemen önce `expected = (4, 64, 46, 1)` ve `tensor.dtype == np.float32` kontrolü yapılır; uymayan hiçbir tensör diske yazılmaz.
6. **`ExtractStats` ve `write_report()` — Rapor Metriklerinin Hesaplanışı (Satır 342–358):**
   - Her başarılı videoda zamansal yeniden örnekleme (`T=64`) **öncesindeki** gerçek geçerli kare sayısı `t_frames = int(l_vis.shape[0])` üzerinden istatistik tutulur:
     - `miss_l = int(np.sum(~l_vis))` $\rightarrow$ Sol elin görünmediği kare sayısı.
     - `miss_r = int(np.sum(~r_vis))` $\rightarrow$ Sağ elin görünmediği kare sayısı.
     - `frames_missing_either += int(np.sum(~(l_vis & r_vis)))` $\rightarrow$ En az bir elin (sol VEYA sağ) görünmediği kare sayısı (`~(l_vis & r_vis)` De Morgan kuralıyla `(~l_vis) | (~r_vis)` demektir).
   - Oranlar bu toplamların `stats.total_frames`'e bölünmesiyle hesaplanır ve `outputs/logs/extract_report.md` dosyasına yazılır.

---

## 3. Ön Deney Bulguları ve Mevcut Çıktıların Yorumu

Danışman hocaya **CEN401-Ö7** toplantısında doğrudan sunulabilecek, `outputs/logs/extract_report.md`, `outputs/sinif_ozet.csv` ve `outputs/prototype_classes.csv` dosyalarından alınmış kesin sayısal bulgular:

1. **Tam Veri Seti Doğrulaması (`01_veri_kontrol.py` & `sinif_ozet.csv`):**
   - Toplam **36.302** RGB video (`train`: 28.142, `val`: 4.418, `test`: 3.742) ve **226** sınıf eksiksiz doğrulanmıştır (`CSV ↔ Disk` farkı: **0**).
   - **Signer-Independent (İşaretçiden Bağımsız) Split:** Toplam 43 işaretçi (`train`: 31 kişi, `val`: 6 kişi, `test`: 6 kişi) arasında kesişim $\emptyset$'dir (veri sızıntısı %0).
   - Sınıf başına örnek dağılımı oldukça dengelidir: tüm 226 sınıfta minimum **121** (`seker`, ClassId=172), maksimum **164** video bulunmaktadır.

2. **30 Sınıflık Prototip Çıkarım Başarısı (`extract_report.md`):**
   - 30 çekirdek TİD sınıfına ait toplam **4.829** hedef videonun **4.828 tanesi (%99,98)** başarıyla işlenmiş ve `(4, 64, 46, 1)` `float32` `.npy` tensörüne dönüştürülmüştür:
     - **Train:** 3.736 işlenen / 1 elenen (toplam 3.737)
     - **Val:** 591 işlenen / 0 elenen (toplam 591)
     - **Test:** 501 işlenen / 0 elenen (toplam 501)
   - **Elenen Tek Video:** Yalnızca 1 eğitim videosu `video_acilamadi` (OpenCV video akışı bozuk/açılamadı) nedeniyle güvenli biçimde atlanmıştır; hiçbir videoda normalizasyon veya boyut hatası yaşanmamıştır.

3. **Kare Düzeyinde Eksik El (Occlusion / Kadraj Dışı) Analizi (`extract_report.md`):**
   - 4.828 videoda toplam **276.217 kare** (video başına ortalama **~57,2 kare** $\approx 1,91$ saniye; $T=64$ seçiminin ne kadar isabetli olduğunu kanıtlar) MediaPipe Holistic'ten geçirilmiştir:
     - **Sol el eksik oranı:** **%14,19** (39.194 / 276.217 kare)
     - **Sağ el eksik oranı:** **%9,02** (24.903 / 276.217 kare)
     - **En az bir el eksik oranı:** **%20,45** (56.481 / 276.217 kare)
   - **Bilimsel Yorum (Hocaya Vurgulanacak Nokta):** Sağ el eksikliğinin (%9,02) sol elden (%14,19) belirgin biçimde düşük olması, Türk İşaret Dili'nde tek elli işaretlerde baskın (dominant) el olarak çoğunlukla sağ elin kullanıldığını, sol elin ise tek elli işaretlerde doğal olarak kadraj altına (dinlenme pozisyonuna) indiğini göstermektedir. Karelerin %20,45'inde en az bir elin `None` dönmesi, `normalizer.py` içindeki **"normalizasyon sonrası sıfır maskeleme + 4. kanalda `confidence=0`"** tasarımımızın neden zorunlu olduğunu sayısal olarak kanıtlamaktadır; eğer eksik el gelen kareleri atsaydık verinin beşte birini kaybedecektik.

4. **Bellek ve Depolama Verimliliği:**
   - Her bir `.npy` tensörü sabit $4 \times 64 \times 46 \times 1 \times 4\text{ byte (float32)} = \mathbf{47.104\text{ byte}} \approx \mathbf{46\text{ KB}}$ yer kaplar.
   - 4.828 videonun tamamının işlenmiş tensör boyutu yalnızca **~222 MB**'tır. Ham videolar (~2 GB+) yerine 222 MB'lık tensörlerle ST-GCN eğitimi yapmak, disk G/Ç (I/O) darboğazını tamamen ortadan kaldırır ve 1 epoch eğitim süresini saniyelere indirir.

---

## 4. Kritik Mimari Kararlar ("Neden Böyle Yaptık?")

### 4.1. Neden RGB Video (3D-CNN / Video Transformer) Yerine İskelet Tabanlı ST-GCN Seçtik?
1. **İşaretçiden Bağımsız (Signer-Independent) Genelleme Gücü:** RGB tabanlı modeller (3D-CNN, I3D) arka planı, kıyafet rengini, aydınlatmayı ve kişinin yüz/vücut görünümünü ezberlemeye (overfitting) çok yatkındır. Nitekim AUTSL orijinal makalesinde (`sincan_autsl_2020`) kullanıcıdan bağımsız (SI) testte RGB baseline doğruluğu %62,02'de kalırken, iskelet/çok-akışlı ST-GCN yaklaşımları aynı veri setinde %90+ doğruluğa çıkmaktadır.
2. **Gerçek Zamanlı CPU Performansı ve Model Boyutu:** Hedefimiz standart bir dizüstü bilgisayarda harici GPU şartı olmadan **25–30 FPS** canlı akış, **< 30 ms** pencere çıkarım süresi ve **< 15 MB** model boyutudur. 3D-CNN modelleri ağır evrişim katmanları nedeniyle CPU'da gerçek zamanlı çalışamazken, $V=46$ düğümlü hafif ST-GCN yalnızca koordinat matrisleri üzerinde çalıştığı için birkaç milisaniyede çıkarım yapar.
3. **Kişisel Verilerin ve Mahremiyetin Korunması:** Sistem kameradan alınan ham görüntüyü diske veya ağa kaydetmez; görüntü anında 46 adet $(x,y,z)$ koordinatına soyutlanır.

### 4.2. Neden MediaPipe'ın 543 Noktasının Tamamını veya Yüz Mimiklerini Almayıp 46 Düğümle Sınırlandırdık?
1. **Hesaplama Karmaşıklığı ($O(V^2)$ Çizge Çarpımı):** ST-GCN'de uzamsal evrişim her katmanda $\hat{A} \in \mathbb{R}^{V \times V}$ komşuluk matrisi ile çarpım içerir. MediaPipe Holistic ham olarak **543 nokta** (468 yüz + 33 vücut pozu + 21 sol el + 21 sağ el) üretir. $543^2 = 294.849$ komşuluk ilişkisi demek iken, $46^2 = \mathbf{2.116}$ ilişkidir (**~140 kat daha az matris işlemi**).
2. **468 Yüz Noktasının Gürültü/Aşırı Uyum (Overfitting) Etkisi:** İzole kelime düzeyindeki TİD işaretlerinde ayırt edici bilginin %95'ten fazlası **el şekli (handshape), elin hareketi (motion) ve elin üst gövdeye göre konumu (location)** üzerindedir (`ozdemir_hand_2024`, `tran_sentence-level_2024`). 468 yüz noktasını grafiğe dahil etmek, el düğümlerini azınlıkta bırakır (42 el düğümüne karşılık 468 yüz düğümü) ve modelin kişinin dudak/yüz yapısına aşırı uyum sağlamasına yol açar.
3. **Neden Sadece 42 El Değil de 46 Düğüm (42 El + 2 Omuz + 2 Dirsek)?** Yalnızca 42 el düğümü alınırsa iki el birbirinden kopuk iki ayrı çizge olur ve elin "baş hizasında mı, göğüs hizasında mı, karın hizasında mı" olduğu bilgisi kaybolur. 2 omuz ve 2 dirseği ekleyip omuz köprüsü (`42-43`) ile bağladığımızda hem iki el tek bir bağlı çizge (connected graph) haline gelir hem de elin gövdeye göre yüksekliği ve kol açısı korunur. (133 düğümlü geniş topoloji ise ara raporda belirtildiği üzere üretim omurgası değil, ilerideki ablasyon çalışması olarak ayrılmıştır).

### 4.3. Kişi Kameraya Yaklaşırsa/Uzaklaşırsa veya Hareket Sırasında Bir El Kadrajdan Çıkarsa Sistem Bunu Nasıl Tolere Ediyor?
1. **Kameraya Yaklaşma/Uzaklaşma ve Kadrajda Sağa/Sola Kayma:**
   - `normalizer.py` içindeki `shoulder_center_and_width()` fonksiyonu her karede koordinatları omuz orta noktasına ($\mathbf{c}$) göre öteler ve iki omuz arasındaki mesafeye ($w$) böler: $\tilde{\mathbf{p}}_i = (\mathbf{p}_i - \mathbf{c}) / w$.
   - Kişi kameraya yaklaştığında görüntüdeki el hareketleri piksel bazında büyür ama kişinin **omuz genişliği ($w$) de aynı oranda büyür**. Bölme işlemi sonucunda normalize koordinatlar kameraya 1 metre uzakta da 2,5 metre uzakta da **birebir aynı ölçekte** kalır (Ölçek ve Öteleme Değişmezliği — *Scale & Translation Invariance*).
2. **Bir Elin Kadrajdan Çıkması veya Kapanması (Occlusion):**
   - Tek elli işaretlerde veya hızlı hareketlerde el kadrajdan çıktığında MediaPipe ilgili el için `None` döndürür.
   - Sistem o kareyi **atmaz** (çünkü diğer el ve kollar hareketine devam etmektedir).
   - `normalize_frame()` önce omuz merkezleme ve ölçeklemeyi tamamlar, **ardından** yalnızca görünmeyen elin 21 düğümünün $(x, y, z)$ koordinatlarını `0.0` ve 4. kanaldaki `confidence` değerini `0.0` yapar. Görünür olan diğer el ve 4 üst gövde düğümü (`42..45`) gerçek koordinatlarıyla korunur.

---

## 5. Danışman Hoca Toplantısı İçin Soru-Cevap Simülasyonu (8 Zorlayıcı Teknik Soru)

### Soru 1: "ST-GCN katmanında komşuluk matrisi $\hat{A}$ ile öznitelik tensörü çarpılırken matris boyutları tam olarak nasıl eşleşiyor?"
> **Cevap:** Hocam, `src/graph/topology_46.py` içindeki `get_normalized_adjacency()` fonksiyonumuz bize `(46, 46)` boyutunda simetrik $\hat{A}$ matrisini veriyor. `src/data_prep/normalizer.py` içindeki `to_ctvm()` fonksiyonumuz ise her videoyu `(C=4, T=64, V=46, M=1)` boyutunda üretiyor. Eğitim sırasında batch boyutu $N$ eklendiğinde model girdisi `(N, 4, 64, 46)` oluyor (`M=1` sıkıştırılıyor). Uzamsal GCN katmanında her $t \in [1..64]$ zaman adımında `(N, C, 46)` boyutlu düğüm öznitelikleri, `(46, 46)` boyutlu $\hat{A}$ matrisiyle düğüm ekseni ($V=46$) üzerinden çarpılıyor (`torch.einsum('nctv,vw->nctw', x, A_hat)`), ardından $1 \times 1$ evrişim ($W$) ile kanal boyutu $C_{\text{in}} \rightarrow C_{\text{out}}$ olarak güncelleniyor.

### Soru 2: "`normalizer.py` içinde görünmeyen elleri neden en başta `(0,0,0)` yapıp geçmediniz de normalizasyon sonrasında sıfırladınız?"
> **Cevap:** Hocam, `src/data_prep/normalizer.py` dosyasındaki `normalize_frame()` fonksiyonunda (Satır 79–87) önce `xyz = (xyz - center) / width` işlemini yapıyoruz. Eğer görünmeyen elin koordinatlarını bu satırdan önce `0.0` yapsaydık, merkezleme formülü o sıfır noktasından omuz merkezini çıkarıp omuz genişliğine bölecekti; yani `(0, 0, 0)` noktası `( -center / width )` gibi sahte ve kişinin ekrandaki konumuna göre değişen bir koordinata dönüşecekti. Normalizasyon **sonrasında** sıfırladığımızda ise görünmeyen el tam olarak yeni koordinat sisteminin orijininde (`0, 0, 0`) ve 4. kanaldaki `confidence = 0.0` bayrağıyla sabitleniyor.

### Soru 3: "Görünmeyen eli sıfırlarken `(0, 0, 0)` noktası aynı zamanda iki omuzun tam ortası değil mi? Model elin gerçekten göğüs ortasında durmasıyla kadraj dışında olmasını nasıl ayırt edecek?"
> **Cevap:** Çok kritik bir nokta hocam; tam bu yüzden tensörümüzü 3 kanallı `(x, y, z)` değil, `NUM_CHANNELS = 4` olarak **`(x, y, z, confidence)`** şeklinde tasarladık (`normalizer.py`, Satır 27 ve Satır 82–90). Eğer kişinin eli gerçekten iki omuzun tam ortasında (göğüs hizasında) duruyorsa koordinatları `(0, 0, 0)` civarında olur ama 4. kanalı **`confidence = 1.0`** olur. El kadraj dışındaysa koordinatları `(0, 0, 0)` ve 4. kanalı **`confidence = 0.0`** olur. Böylece ST-GCN ilk katmandaki ağırlıklarıyla iki durumu net biçimde birbirinden ayırabiliyor.

### Soru 4: "Videoların kimisi 40 kare kimisi 90 kare. `resample_temporal()` ile hepsini $T=64$ kareye çekmek işaretin hız bilgisini bozmuyor mu veya kare kaybına yol açmıyor mu?"
> **Cevap:** Hocam, `src/data_prep/normalizer.py` içindeki `resample_temporal()` fonksiyonunda (Satır 93–120) kırpma (cropping) veya sıfırla doldurma (zero-padding) yerine `np.linspace(0, t_in - 1, num=64)` ile **zamansal lineer interpolasyon** kullandık. Kırpma yapsaydık 90 karelik videonun son 26 karesindeki işaret bitişini kaybederdik. Lineer örnekleme ise hareketin tüm yörüngesini (başlangıç, tepe noktası ve bitişini) koruyarak 64 kareye ölçekliyor. Ayrıca bu yöntem doğal bir **zamansal hız normalizasyonu (temporal speed invariance)** sağlıyor: Aynı işareti yavaş yapan bir kişiyle (85 kare) hızlı yapan bir kişinin (45 kare) tensörleri aynı zamansal faza hizalanmış oluyor. Üstelik 4.828 videodaki gerçek ortalamamız **57,2 kare** olduğu için 64 kareye dönüşümde minimum interpolasyon uygulanıyor.

### Soru 5: "Tek bir el görünmediğinde neden o taraftaki dirsek ve omzu da sıfırlamıyorsunuz?"
> **Cevap:** `src/data_prep/normalizer.py` içinde `LEFT_MASK_NODES = tuple(range(0, 21))` ve `RIGHT_MASK_NODES = tuple(range(21, 42))` olarak yalnızca el düğümlerini maskeliyoruz; `42, 43, 44, 45` indeksli omuz ve dirseklere dokunmuyoruz. Çünkü `scripts/02_extract_keypoints.py` içinde (Satır 146) bir karenin işlenmesi için MediaPipe Pose'un algılanmış olması şart. El hareket hızından dolayı bulanıklaşıp tek bir karede MediaPipe Hand tarafından kaçırılsa bile, Pose modeli dirsek ve omzu takip etmeye devam ediyor. Dirseğin konumu kolun nereye uzandığını gösterdiği için çizgedeki kol zincirini (`_ARM_EDGES`) koparmamış oluyoruz.

### Soru 6: "`topology_46.py` içinde gerçekte kemik olmayan parmak ucu kenarlarını (`_FINGERTIP_EDGES`) neden komşuluk matrisine eklediniz?"
> **Cevap:** Hocam, `src/graph/topology_46.py` Satır 69'da tanımladığımız `(4,8), (8,12), (12,16), (16,20)` kenarları anatomik kemik değil, el şeklini (handshape) yakalamak için eklenen fonksiyonel kenarlardır (literatürde `ozdemir_hand_2024` çalışmasına dayanır). Sadece anatomik kemikleri kullansaydık, başparmak ucu (`4`) ile işaret parmağı ucunun (`8`) birbirine değip değmediğini anlamak için bilginin bilek (`0`) üzerinden 8 düğüm dolaşması gerekirdi; bu da 8 derinlikli GCN katmanı ve aşırı yumuşama (over-smoothing) demek. Parmak uçları arasına doğrudan kenar koyarak ilk GCN katmanında parmak uçları arası kapanma/açılma ilişkisini yakalıyoruz.

### Soru 7: "`02_extract_keypoints.py` içinde `pack_raw_frame` görünmeyen ellere önce `np.nan` yazıyor, sonra `np.nan_to_num` ile sıfırlıyorsunuz. Neden doğrudan sıfır yazmadınız?"
> **Cevap:** Hocam, `src/data_prep/normalizer.py` dosyamız iki farklı kullanım senaryosunu destekliyor:
> 1. `02_extract_keypoints.py` gibi açıkça `l_vis` ve `r_vis` boolean dizilerini tutan boru hatları,
> 2. Dışarıdan görünürlük maskesi verilmeden (`left_visible=None`) doğrudan ham `keypoints` dizisi gönderilen durumlar.  
> İkinci durumda `normalize_sequence()` içindeki `_infer_hand_visibility()` fonksiyonu (Satır 190) elin görünüp görünmediğini `np.isfinite(hand[..., :3])` (yani `NaN` olup olmadığı) üzerinden otomatik anlıyor. `02_extract_keypoints.py` Satır 189'da ise zaten `l_vis` ve `r_vis` boolean dizilerini açıkça `normalize_sequence(kp, left_visible=l_vis, right_visible=r_vis)` fonksiyonuna parametre olarak geçtiğimiz için, normalizasyon sırasında `NaN` kaynaklı aritmetik uyarı çıkmaması adına `np.nan_to_num(kp, nan=0.0)` ile güvenli temizlik yapıyoruz.

### Soru 8: "Bu yazdığınız `normalizer.py` ve `topology_46.py` dosyaları, Bahar döneminde gerçek zamanlı web kamerası arayüzüne geçtiğimizde nasıl kullanılacak? Yeniden kod mu yazacağız?"
> **Cevap:** Hayır hocam, mimariyi tam olarak yeniden kullanılabilir (reusable) şekilde kurduk. Canlı kamera akışında (`cv2.VideoCapture(0)`) her kare geldiğinde:
> 1. Yine `pack_raw_frame()` ve `normalize_frame()` çağrılarak o kare anında `(46, 4)` boyutunda normalize edilecek ve 64 elemanlı bir kayan pencere tamponuna (`collections.deque(maxlen=64)`) eklenecek.
> 2. Tampondaki kareler `normalize_sequence()` (veya doğrudan `resample_temporal()` + `to_ctvm()`) üzerinden geçirilerek eğitimdekiyle **birebir aynı matematiksel dağılıma sahip** `(4, 64, 46, 1)` tensörü üretilecek ve ST-GCN modeline verilecek. Yani eğitim ile canlı çıkarım (inference) arasında hiçbir ön-işleme farkı (train-serving skew) olmayacak.
