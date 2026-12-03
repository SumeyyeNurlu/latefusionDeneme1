# Görüntü ve Metin Verilerinin Geç Füzyonu ile Açıklanabilir Karar Destek Sistemi

Metin ve görüntü modelleri ayrı ayrı eğitilir, tahmin olasılıkları sonradan birleştirilir (**late fusion**) ve her kararda
hangi kaynağın ne kadar katkı verdiği açıklanır (**XAI**, modalite düzeyinde Shapley). Yöntem alana özgü değil; iki veri setinde sınanıyor:

- **CrisisMMD** (humanitarian görevi; ana deneylerde literatürdeki standart *agreed label* bölünmesi, 5 sınıf): afet tweet'lerinin metni ve görseli → metin modeli + görüntü modeli → füzyon
- **MVSA-Single** (duygu analizi, 3 sınıf): tweet metni ve görseli; metin ve görsel **ayrı ayrı** etiketli → çelişki ve açıklama insan etiketiyle doğrulanıyor
- **AIDER** (İHA görüntüleri, 4 sınıf: yangın, sel, yıkım, normal) → ayrı görüntü modeli

## Dosyalar

| Dosya | Ne yapıyor | Durum |
|---|---|---|
| `deneme1.ipynb` | CrisisMMD görüntü modeli (ResNet18). Veri keşfi + eğitim + dev/test değerlendirmesi, olasılıkları `outputs/` klasörüne kaydeder | ✅ çalışıyor |
| `01_crisismmd_metin.ipynb` | CrisisMMD metin modeli (DistilBERT), olasılıkları `outputs/` klasörüne kaydeder | ✅ çalışıyor |
| `01b_crisismmd_gorsel.ipynb` | `deneme1` içindeki görüntü modelinin temiz hali olacak | ⏳ boş |
| `02_aider_iha.ipynb` | AIDER görüntü modeli (ResNet18) | ✅ çalışıyor |
| `03_fusion.ipynb` | Metin + görüntü olasılıklarını birleştirme (ortalama, ağırlıklı, çarpım, lojistik regresyon, örneğe göre uyarlanır ağırlık) + çelişki analizi + kalibrasyon | ✅ çalışıyor |
| `04_aciklanabilirlik.ipynb` | Her füzyon kararında metin ve görüntünün katkısı (modalite düzeyinde Shapley), örnek açıklamalar | ✅ çalışıyor |
| `05_mvsa.ipynb` | MVSA-Single: metin + görüntü modeli, füzyon, çelişki analizi, Shapley ve açıklamanın insan etiketiyle sadakat testi (hepsi tek notebook'ta) | ✅ çalışıyor |
| `06_veri_butunlugu.ipynb` | Veri sızıntısı analizi: eğitim ile test arasında kopya/çok benzer görsel ve metinler, grup tabanlı bölünmenin doğrulanması | ✅ çalışıyor |
| `ortak.py` | AIDER sınıf tanımları ve eşlemesi | |
| `src/` | Ortak kod: veri yükleme ve sızıntısız bölünmeler (`veri.py`), eğitim (`egitim.py`), füzyon ve istatistik (`fuzyon.py`), açıklama (`aciklama.py`), sonuç özeti (`analiz.py`) | |
| `deneyler/` | Bütün eğitimleri çok tohumlu çalıştıran betik (`calistir.py`), ilerleme çubuğu (`ilerleme.py`) | |
| `arayuz/` | Karar destek arayüzü: test örneklerini gezme ve yeni metin/görüntü için canlı tahmin + açıklama (`sunucu.py`, `sayfa.html`, `modelleri_hazirla.py`) | ✅ çalışıyor |
| `bolunmeler/` | Sabit eğitim/dev/test bölünmeleri ve kopya işaretleri (CSV); herkes aynı bölünmeyi kullanır | |

> **Not:** `01`–`05` notebook'ları ilk denemelerdir ve eski (rastgele, sızıntılı) bölünmeyi kullanır. Güncel sonuçlar
> `deneyler/` ile üretilir; füzyon (`deneyler/fuzyon_analizi.py`) ve açıklama (`deneyler/aciklama_analizi.py`) yeni modellerle yeniden yapıldı.

## Kurulum

### 1. Repoyu indir
```bash
git clone https://github.com/SumeyyeNurlu/latefusionDeneme1.git
cd latefusionDeneme1
```

### 2. Python ortamı
Python 3.14 kullanılıyor.
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```
VS Code'da notebook açınca sağ üstten kernel olarak `.venv` seçin.

### 3. Veriler (GitHub'da yok, ayrıca indirilmeli)
Veriler büyük olduğu için git'e eklenmiyor (`.gitignore`). Proje klasörüne şu yapıda koyun:

```
latefusionDeneme1/
├── data_image/                  # CrisisMMD görselleri (~1.8 GB, 18.082 dosya)
│   ├── california_wildfires/
│   ├── hurricane_harvey/
│   ├── hurricane_irma/
│   ├── hurricane_maria/
│   ├── iraq_iran_earthquake/
│   ├── mexico_earthquake/
│   └── srilanka_floods/
└── datasets/
    ├── AIDER/                   # AIDER görselleri (~276 MB, 6.433 dosya)
    │   ├── collapsed_building/
    │   ├── fire/
    │   ├── flooded_areas/
    │   ├── normal/
    │   └── traffic_incident/
    └── MVSA_Single/             # MVSA-Single (~210 MB)
        ├── data/                # 1.jpg, 1.txt, 2.jpg, ... (4.869 görsel + metin)
        └── labelResultAll.txt   # her tweet için "metin_etiketi,görsel_etiketi"
```

- **CrisisMMD:** Tweet metinleri ve etiketler notebook çalışınca Hugging Face'ten (`QCRI/CrisisMMD`) otomatik iner.
  Görseller ise inmez: CrisisMMD v2.0 paketindeki `data_image` klasörünü proje köküne koyun
  (https://crisisnlp.qcri.org/crisismmd). En kolayı klasörü proje sahibinden almak.
- **AIDER:** `datasets/AIDER/` klasörünü proje sahibinden alın.
- **MVSA-Single:** Orijinal site artık erişilemiyor. Görseller ve metinler Hugging Face aynasından (`xwycyj/MVSA-Single`, `data.zip`),
  `labelResultAll.txt` ise GitHub'daki `shivakhoshhal94/mvsa_emotion_fusion` deposunun `data/` klasöründen alındı
  (etiketler aynadaki `test.json` ile karşılaştırıldı, 487 örneğin hepsi eşleşiyor). En kolayı klasörü proje sahibinden almak.

Her şeyin doğru yerde olduğunu kontrol etmek için: `deneme1.ipynb` dosyasının sonundaki kontrol hücresi `eksik: 0 bozuk: 0` yazmalı.

## Çalıştırma sırası

1. `deneme1.ipynb` → görüntü modeli (Apple M çipte 3 epoch ≈ 7 dk)
2. `01_crisismmd_metin.ipynb` → metin modeli (3 epoch ≈ 16 dk; ilk çalıştırmada DistilBERT ~260 MB iner)
3. `02_aider_iha.ipynb` → AIDER modeli
4. `03_fusion.ipynb` → füzyon (eğitim yok, birkaç saniye; 1. ve 2. adımların `outputs/` dosyalarına ihtiyaç duyar)
5. `04_aciklanabilirlik.ipynb` → kaynak katkıları (eğitim yok, birkaç saniye)
6. `05_mvsa.ipynb` → MVSA-Single'da bütün hat (metin modeli 3 epoch ≈ 4 dk, görüntü özellikleri ≈ 30 sn; diğerlerinden bağımsız)

İki eğitimi aynı anda çalıştırmayın: ikisi de GPU'yu (MPS) kullanır, yavaşlar ve sayısal kararsızlığa (NaN) yol açabilir.

### Güncel deneyler (çok tohumlu)

```bash
.venv/bin/python -m deneyler.calistir liste                  # bütün deneyler ve durumları
.venv/bin/python -m deneyler.calistir crisismmd:metin_distilbert   # tek deney (5 tohum)
.venv/bin/python -m deneyler.ilerleme                        # ilerleme çubuğu
```

- Her deney 5 farklı tohumla çalışır; sonuçlar "ortalama ± standart sapma" olarak raporlanır.
- Epoch sayısı sabit değildir: dev makro F1 iyileşmeyi bırakınca erken durdurma devreye girer, en iyi epoch'un ağırlıkları kullanılır.
- Yarıda kalan deney kaldığı yerden devam eder (biten tohumlar atlanır). Sonuçlar `outputs/deneyler/<veri>/<deney>/tohum<n>.npz`.
- Metin eğitiminde sonlu olmayan kayıp/gradyan içeren adımlar atlanır; bir epoch'ta %10'dan fazlaysa eğitim hata vererek durur.

Notebook'lar şunları üretir (bunlar da git'te yok):
- `checkpoints/` → eğitilmiş model ağırlıkları
- `outputs/` → füzyon için olasılıklar:
  - `crisismmd_gorsel_{dev,test}_probs.npy`, `crisismmd_metin_{dev,test}_probs.npy` (2237 × 8)
  - `crisismmd_{dev,test}_image_ids.npy` → satır eşleşmesi için; iki modelin satır sırası aynı
  - `aider_test_probs.npy`, `aider_test_labels.npy`
  - `mvsa_bolunme.csv` (eğitim/dev/test bölünmesi), `mvsa_{metin,gorsel}_{dev,test}_probs.npy`, `mvsa_fusion_sonuclar.csv`, `mvsa_kaynak_katkisi_test.csv`

## Güncel sonuçlar: tek kaynaklı modeller (sızıntısız bölünme, 5 tohum)

Test makro F1, ortalama ± standart sapma. Görüntü modelleri donuk omurga + doğrusal katman, metin modelleri tam ince ayar.

| Model | CrisisMMD (5 sınıf) | MVSA (3 sınıf) | AIDER (4 sınıf) |
|---|---|---|---|
| Görüntü: ResNet18 | 0.622 ± 0.008 | 0.511 ± 0.008 | 0.961 ± 0.010 |
| Görüntü: ResNet50 | 0.658 ± 0.008 | 0.495 ± 0.011 | 0.964 ± 0.003 |
| Görüntü: CLIP ViT-B/32 | **0.746 ± 0.013** | 0.594 ± 0.023 | **0.983 ± 0.003** |
| Metin: DistilBERT | 0.741 ± 0.016 | 0.595 ± 0.018 | – |
| Metin: BERTweet | 0.719 ± 0.011 | **0.640 ± 0.017** | – |

- CrisisMMD'de en iyi görüntü (CLIP) ve en iyi metin modeli neredeyse eşit güçte.
- CrisisMMD test örneklerinin %11'inin eğitimde çok benzer bir kopyası var; bunlar çıkarıldığında skorlar 0.01–0.02 düşüyor (CLIP 0.729, DistilBERT 0.731).
- Sınıf ağırlığı ablasyonu (ResNet18): karekök ağırlık ≈ ağırlıksız, ters frekans ağırlığı dengesiz veri setlerinde (CrisisMMD, MVSA) en kötü.
- Tohum sayısının gerekçesi: `outputs/sekiller/tohum_kararliligi.png` (tek tohum 0.025'e kadar yanıltabiliyor, 3–5 tohumda ortalama oturuyor).

## Güncel sonuçlar: geç füzyon (5 tohum çifti)

`python -m deneyler.fuzyon_analizi`. Metin tohumu t ile görüntü tohumu t birleştirilir; bütün ayarlar yalnızca dev'de seçilir.
Kullanılan modeller önceden konan kurala göre seçildi (dev farkı ≥ 0.01 değilse daha basit model):
CrisisMMD → DistilBERT + CLIP, MVSA → BERTweet + CLIP.

| Yöntem | CrisisMMD makro F1 | CrisisMMD ağırlıklı F1 | MVSA makro F1 | MVSA ağırlıklı F1 |
|---|---|---|---|---|
| Yalnız metin | 0.741 ± 0.016 | 0.815 ± 0.004 | 0.640 ± 0.017 | 0.724 ± 0.010 |
| Yalnız görüntü | 0.746 ± 0.013 | 0.846 ± 0.006 | 0.594 ± 0.023 | 0.681 ± 0.015 |
| **Basit ortalama** | **0.833 ± 0.008** | **0.890 ± 0.004** | **0.686 ± 0.019** | **0.766 ± 0.009** |
| Ağırlıklı ortalama (w dev'de) | 0.833 ± 0.021 | 0.883 ± 0.009 | 0.686 ± 0.019 | 0.766 ± 0.009 |
| Çarpım | 0.851 ± 0.013 | 0.896 ± 0.003 | 0.689 ± 0.024 | 0.765 ± 0.012 |
| Uyarlanır ağırlık (entropi) | 0.828 ± 0.025 | 0.882 ± 0.014 | 0.684 ± 0.018 | 0.763 ± 0.008 |
| Yığınlama (lojistik regresyon) | 0.833 ± 0.013 | 0.879 ± 0.007 | 0.639 ± 0.012 | 0.730 ± 0.013 |

- **Füzyon, dev'de seçilen en iyi tek modelden anlamlı şekilde iyi:** basit ortalama CrisisMMD'de 5/5 tohumda (makro ve ağırlıklı F1),
  MVSA'da 4/5 tohumda anlamlı (tohum başına küme bootstrap'ı, %95 GA). Kazanç CrisisMMD'de bütün sınıflarda görülüyor ve
  kopyasız test alt kümesinde de korunuyor (0.731 → 0.819).
- **Basit kurallar yeterli:** dev'de ayarlanan ağırlık, örneğe göre uyarlanır ağırlık ve yığınlama basit ortalamayı geçemiyor;
  yığınlama MVSA'nın küçük dev setinde aşırı uyuyor. Çarpım CrisisMMD'de sayısal olarak en yüksek ama dev'e göre seçilmediği için
  üstünlük iddia edilmiyor.
- **Tamamlayıcılık:** CrisisMMD'de iki model test örneklerinin %26'sında farklı tahmin ediyor; en az birinin doğru olduğu oran %94.6.
  Yalnız birinin doğru olduğu durumlarda füzyon doğru tarafı %73 seçiyor (tek başına metin %43). MVSA'da çelişki %39, doğru seçim %69.
- **Uyarı:** CrisisMMD'de `affected_individuals` sınıfının testte yalnız 9 örneği var; makro F1'deki oynaklığın büyük kısmı bu sınıftan.
  Bu yüzden ağırlıklı F1 de raporlanıyor.

## Güncel sonuçlar: açıklama (modalite Shapley, 5 tohum)

`python -m deneyler.aciklama_analizi`. Basit ortalama füzyonunun her kararında metnin ve görüntünün katkısı,
iki oyunculu kesin Shapley değeriyle (taban: eğitim setindeki sınıf öncülü).

**Sadakat testi (MVSA, insan etiketiyle; bağımsız kanıt).** MVSA'da metin ve görsel ayrı etiketli. Doğru kararlarda:

| Ortak etiketin kaynağı | Ortalama metin payı |
|---|---|
| Metin (görsel farklı etiketli) | **0.813 ± 0.043** |
| İkisi aynı | 0.619 ± 0.063 |
| Görsel (metin farklı etiketli) | **0.403 ± 0.079** |

Fark her tohumda anlamlı (tek yönlü Mann-Whitney, en büyük p = 5.2e-6; AUC 0.80 ± 0.03): açıklama, kararı taşıyan
kaynağı insanlarla uyumlu şekilde gösteriyor.

**Genel tablo.** Ortalama metin payı CrisisMMD'de 0.54, MVSA'da 0.54; kararların yaklaşık yarısında metin baskın.
CrisisMMD'de altyapı hasarı (0.46) ve diğer faydalı bilgi (0.47) kararlarında görüntü, kurtarma/bağış (0.58) kararlarında metin daha etkili.

**Tutarlılık kontrolleri (tanım gereği beklenen, bağımsız kanıt değil).** İki oyunculu kesin Shapley'de
φ_metin − φ_görüntü = v_metin − v_görüntü, yani baskın kaynak seçilen sınıfa daha yüksek olasılık veren modeldir ve tabandan bağımsızdır:
- Baskın kaynak üç farklı tabanda (sınıf öncülü, düzgün, ortalama tahmin) %100 aynı; payların sıralaması da neredeyse aynı (Spearman ≥ 0.97).
- Baskın kaynak tabanla değiştirilince karar CrisisMMD'de %24, MVSA'da %34 oranında değişiyor; diğer kaynak değiştirilince %0.4 ve %4.
- Yalnız bir modelin doğru olduğu ve füzyonun doğru karar verdiği örneklerde açıklama doğru modeli ~%100 gösteriyor.

## Güncel sonuçlar: erken füzyon mu, geç füzyon mu? (5 tohum)

`python -m deneyler.calistir erken` ve `python -m deneyler.erken_karsilastirma`. Adil karşılaştırma için iki yaklaşım da **aynı donuk
CLIP özelliklerini** kullanıyor (görüntü kodlayıcısı + metin kodlayıcısı, 512'şer boyut). Erken füzyon: iki özellik birleştirilip tek
sınıflandırıcıya veriliyor (doğrusal ya da 512 gizli birimli MLP). Geç füzyon: iki ayrı doğrusal başlığın olasılık ortalaması.

| Yöntem | CrisisMMD makro F1 | CrisisMMD ağırlıklı F1 | MVSA makro F1 | MVSA ağırlıklı F1 |
|---|---|---|---|---|
| Yalnız görüntü (CLIP) | 0.746 ± 0.013 | 0.846 ± 0.006 | 0.594 ± 0.023 | 0.681 ± 0.015 |
| Yalnız metin (CLIP, donuk) | 0.697 ± 0.012 | 0.806 ± 0.004 | 0.587 ± 0.019 | 0.676 ± 0.013 |
| Erken füzyon (doğrusal) | 0.811 ± 0.015 | 0.879 ± 0.011 | 0.616 ± 0.013 | 0.711 ± 0.009 |
| Erken füzyon (MLP) | 0.825 ± 0.011 | 0.878 ± 0.003 | 0.628 ± 0.013 | 0.725 ± 0.008 |
| **Geç füzyon (aynı özellikler)** | **0.833 ± 0.010** | **0.888 ± 0.005** | **0.655 ± 0.019** | **0.740 ± 0.013** |
| Geç füzyon (ana sistem, ince ayarlı metin) | 0.833 ± 0.008 | 0.890 ± 0.004 | 0.686 ± 0.019 | 0.766 ± 0.009 |

- Aynı özelliklerle geç füzyon, erken füzyondan 40 tohum karşılaştırmasının 37'sinde önde; hiçbir tohumda erken füzyon anlamlı şekilde
  daha iyi değil. Tohum başına anlamlılık sınırlı (MVSA doğrusalda 2/5, diğerlerinde 0–1/5), bu yüzden iddia
  "geç füzyon en az erken füzyon kadar iyi" düzeyinde tutuluyor. Tohumlar aynı test setini paylaştığı için 37/40 ayrı bir test olarak sunulmuyor.
- Geç füzyon bu doğrulukla birlikte erken füzyonun veremediği şeyleri veriyor: her kararda kaynak payının açıklanması,
  bir kaynak eksikken çalışabilme ve kaynak modellerin ayrı ayrı geliştirilebilmesi.
- CrisisMMD'de donuk CLIP metni ile ince ayarlı DistilBERT füzyonda aynı sonucu veriyor; MVSA'da BERTweet ince ayarı füzyona +0.03 katıyor.

## Karar destek arayüzü

Ek paket gerektirmez (Python standart kütüphanesi ile çalışan yerel bir sunucu):

```bash
python -m arayuz.sunucu        # → http://127.0.0.1:8765
```

- **Test örnekleri**: CrisisMMD ve MVSA-Single test kümesini gezme. Her örnekte görüntü, metin, gerçek etiket, iki modelin ve füzyonun sınıf olasılıkları, metin ve görüntünün Shapley katkısı ve kararı özetleyen bir cümle gösterilir. "Modeller farklı sınıf tahmin etmiş", "bir model yanılmış, füzyon doğru karar vermiş", "füzyon yanlış" filtreleri vardır. Olasılıklar tezde raporlanan modellerin (tohum 0) kayıtlı test çıktılarıdır; ek eğitim gerekmez.
- **Yeni örnek**: girilen metin ve/veya görüntü için canlı tahmin ve açıklama. Tek kaynak girilirse karar o kaynaktan verilir (geç füzyonun eksik kaynağa dayanıklılığı). Önce modeller kaydedilmelidir (tohum 0, ana sistemle aynı ayarlar; CrisisMMD ~25 dk, MVSA ~25 dk):

```bash
python -m arayuz.modelleri_hazirla      # checkpoints/arayuz/<veri>/
```

Yeniden eğitilen canlı modeller tezdeki tohum 0 modelleriyle aynı ayarlara sahiptir ama GPU (MPS) tam tekrarlanabilir olmadığı için skorları biraz farklıdır (test makro F1, metin: CrisisMMD 0,725 / tezde 0,717, MVSA 0,682 / tezde 0,642; görüntü: 0,746 ve 0,620). Değerler `checkpoints/arayuz/<veri>/bilgi.json` dosyasındadır.

Sunucu yalnızca bu bilgisayardan (127.0.0.1) erişilebilir; girilen veriler dışarı gönderilmez.

Belirli bir örnek doğrudan adresle açılabilir: `?v=crisismmd&f=kurtarma&i=79` (v: veri seti, f: filtre — `celiski`, `kurtarma`, `yanlis`; i: test örneği sırası; `?sekme=yeni` yeni örnek sekmesini açar). Tezdeki Şekil 4.5 bu adresten alınmıştır.

## Literatürle karşılaştırma

Sayılar ilgili makalelerin kendi tablolarından alındı (aşağıdaki notlara bakın). Bizim sonuçlarımız 5 tohum ortalaması, literatürdekiler tek çalıştırma.

**CrisisMMD humanitarian, agreed label bölünmesi (aynı test seti: 955 örnek, 5 sınıf).**

| Çalışma | Kaynak | Doğruluk | F1 |
|---|---|---|---|
| Ofli vd. (2020) | Metin | 70.4 | 67.7* |
| Ofli vd. (2020) | Görüntü | 76.8 | 76.3* |
| Ofli vd. (2020) | Metin + görüntü | 78.4 | 78.3* |
| Bu çalışma | Metin (DistilBERT) | 81.4 ± 0.5 | ağırlıklı 81.5 ± 0.4 / makro 74.1 ± 1.6 |
| Bu çalışma | Görüntü (CLIP, donuk) | 84.5 ± 0.5 | ağırlıklı 84.6 ± 0.6 / makro 74.6 ± 1.3 |
| **Bu çalışma** | **Geç füzyon (basit ortalama)** | **89.0 ± 0.3** | **ağırlıklı 89.0 ± 0.4 / makro 83.3 ± 0.8** |

\* Ofli vd. F1'in makro mu ağırlıklı mı olduğunu belirtmiyor; sınıf dağılımı çok dengesiz olduğu için (9 ile 504 örnek arası)
değerler ağırlıklı ortalamaya daha yakın görünüyor, bu yüzden asıl karşılaştırma doğruluk ve ağırlıklı F1 üzerinden yapılmalı.
Test bölünmesi birebir aynı (sınıf sayıları 9/81/504/235/126 eşleşiyor). Makaledeki görüntü modelinin karışıklık matrisinden
hesaplanan doğruluk (745/955 = %78.0) tablodaki 76.8 ile tutmuyor.

**MVSA-Single (doğrudan karşılaştırma mümkün değil).** Önceki çalışmalar yayımlanmamış rastgele bölünmeler kullandığı için
sonuçları birbiriyle bile karşılaştırılamıyor (Cheema vd., 2021). Cheema vd. aynı etiket kuralıyla 10 katlı çapraz doğrulama yapıp
MultiSentiNet'i (Xu ve Mao, 2017; makalede 69.8 doğruluk) yeniden çalıştırdığında 63.3 doğruluk / 59.1 ağırlıklı F1 buluyor;
en iyi modelleri (CLIP görüntü + RoBERTa metin) 75.3 doğruluk / 73.8 ağırlıklı F1. Bizim geç füzyonumuz kopya gruplarını ayıran
daha sıkı bir bölünmede 76.9 ± 0.6 doğruluk / 76.6 ± 0.9 ağırlıklı F1 veriyor: aynı mertebede, protokoller farklı olduğu için
"daha iyi" iddiası yapılmıyor.

**AIDER.** Kyrkou ve Theocharides 5 sınıfla (trafik kazası dahil) ve farklı bir bölünmeyle çalışıyor; bizim 4 sınıflı alt kümemizle karşılaştırılmıyor.

## İlk denemelerin sonuçları (eski bölünme, yalnızca tarihçe için)

Aşağıdaki sayılar eski rastgele bölünmeyle ve tek çalıştırmayla elde edildi; `06_veri_butunlugu.ipynb` bu bölünmelerde
eğitim–test sızıntısı buldu. Güncel füzyon ve açıklama sonuçları yukarıda.

CrisisMMD humanitarian (8 sınıf, çok dengesiz); iki modelde de sınıf ağırlıklı loss:

| Model | Test doğruluk | Test makro F1 |
|---|---|---|
| Görüntü (ResNet18, gövde donuk) | 0.51 | 0.314 |
| Metin (DistilBERT) | 0.54 | 0.355 |
| Füzyon: ağırlıklı ortalama (metin 0.45) | 0.592 | 0.403 |
| Füzyon: basit ortalama | 0.589 | 0.405 |
| **Füzyon: uyarlanır ağırlık, entropi (dev'de en iyi)** | **0.586** | **0.404** |
| Füzyon: uyarlanır ağırlık, en yüksek olasılık | 0.591 | 0.408 |
| Füzyon: çarpım | 0.593 | 0.389 |
| Füzyon: lojistik regresyon | 0.496 | 0.376 |

Sınıflar çok dengesiz olduğu için (24 ile 5.260 örnek arası) asıl ölçü **makro F1**.

Füzyon, en iyi tek modele (metin) göre test makro F1'i **0.355 → ~0.40** (+5 puan), doğruluğu 0.54 → 0.59 çıkarıyor.
Bu kazanç **anlamlı** (bootstrap %95 güven aralığı: +0.021 ile +0.075 arası).

**Çelişen kaynaklar:** Test örneklerinin %59'unda metin ve görüntü farklı sınıf tahmin ediyor.
Yalnızca bir kaynağın haklı olduğu çelişkilerde füzyon doğru kaynağı %64 oranında seçiyor (tek başına metin %54).
Her örnekte daha emin olan kaynağa daha çok ağırlık veren **uyarlanır ağırlıklandırma**, sabit ağırlıklı ortalamadan
anlamlı şekilde daha iyi değil (fark güven aralıkları 0'ı içeriyor). Sebebi kalibrasyon değil: temperature scaling ile bulunan sıcaklıklar 1'e çok yakın (metin 1.08, görüntü 0.96), yani modeller zaten
makul ölçüde kalibre (test ECE: metin 0.089 → 0.064, görüntü ~0.04). Kalibrasyondan sonra da füzyon sonuçları değişmiyor (makro F1 ~0.40–0.41).
Asıl açıklama: çelişkide daha emin olan model ancak %62 oranında haklı, ve olasılıkların ortalamasını almak zaten
örtük olarak daha emin olan modele daha çok ağırlık veriyor. Bu yüzden ek bir güven tabanlı ağırlık yeni bilgi katmıyor.
Hâlâ zayıf olan sınıflar: `missing_or_found_people` (test'te 5 örnek, F1 = 0) ve `vehicle_damage` (19 örnek, F1 ≈ 0.09).

**Karar hangi kaynağa dayanıyor? (modalite Shapley, test seti)**
- Kararların %65'inde baskın kaynak metin, %35'inde görüntü.
- %32'sinde iki kaynak da kararı destekliyor; %44'ünde sadece metin, %23'ünde sadece görüntü destekliyor (diğeri karşı çıkıyor).
- Sınıfa göre çok değişiyor: `injured_or_dead_people` (%95) ve `rescue_volunteering_or_donation_effort` (%90) kararları neredeyse tamamen metne,
  `infrastructure_and_utility_damage` kararları ise ağırlıklı olarak görüntüye dayanıyor (metin payı %45).

### MVSA-Single (duygu analizi, 3 sınıf)

4.869 tweet; metin ve görsel ayrı etiketli. Standart kuralla ortak etiket üretildi (pozitif-negatif çelişen 358 örnek atıldı → 4.511),
tabakalı %80/%10/%10 bölünme. Aynı hat hiçbir değişiklik yapılmadan uygulandı:

| Model | Test doğruluk | Test makro F1 |
|---|---|---|
| Görüntü (ResNet18, gövde donuk) | 0.595 | 0.520 |
| Metin (DistilBERT) | 0.690 | 0.560 |
| **Füzyon: ağırlıklı ortalama (metin 0.60)** | **0.724** | **0.609** |
| Füzyon: basit ortalama | 0.715 | 0.608 |
| Füzyon: uyarlanır, en yüksek olasılık | 0.710 | 0.600 |
| Füzyon: uyarlanır, entropi | 0.706 | 0.598 |

- Füzyonun metne göre kazancı **anlamlı** (%95 GA: +0.017 ile +0.084). Uyarlanır ağırlık yine ağırlıklı ortalamadan farklı değil → CrisisMMD bulgusu tekrar ediyor.
- Tahmin çelişkisi test örneklerinin %39'unda; tek kaynak haklıyken füzyon doğru kaynağı %72.6 seçiyor (tek başına metin %63.7).
- **Açıklamanın sadakat testi (insan etiketiyle):** doğru kararlarda ortak etiket metinden geldiğinde ortalama metin payı **0.90**,
  görselden geldiğinde **0.54**, ikisi aynıyken 0.76. Fark anlamlı (Mann-Whitney p = 1.3e-6) → Shapley açıklaması kararı taşıyan kaynağı izliyor.

### AIDER

AIDER (4 sınıf): test doğruluk 0.949, makro F1 0.948.

## Birlikte çalışma kuralları

- Tek branch kullanıyoruz: herkes doğrudan `main`'de çalışıyor.
- Çalışmaya başlamadan önce: `git pull`
- **Aynı notebook'u aynı anda düzenlemeyin.** Notebook dosyalarındaki git çakışmalarını çözmek çok zor. Kim hangi notebook'ta çalışıyor, önceden konuşun.
- Bitirince hemen commit + push yapın, bekletmeyin.
- Veri, model ağırlığı ve `outputs/` dosyalarını commit'lemeyin (zaten `.gitignore`'da).
