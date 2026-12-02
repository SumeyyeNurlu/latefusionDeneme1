# Görüntü ve Metin Verilerinin Geç Füzyonu ile Açıklanabilir Karar Destek Sistemi

Metin ve görüntü modelleri ayrı ayrı eğitilir, tahmin olasılıkları sonradan birleştirilir (**late fusion**) ve her kararda
hangi kaynağın ne kadar katkı verdiği açıklanır (**XAI**, modalite düzeyinde Shapley). Yöntem alana özgü değil; iki veri setinde sınanıyor:

- **CrisisMMD** (humanitarian görevi, 8 sınıf): afet tweet'lerinin metni ve görseli → metin modeli + görüntü modeli → füzyon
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
| `ortak.py` | AIDER sınıf tanımları ve eşlemesi | |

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

İki eğitimi aynı anda çalıştırmayın: ikisi de GPU'yu (MPS) kullanır ve yavaşlar.

Notebook'lar şunları üretir (bunlar da git'te yok):
- `checkpoints/` → eğitilmiş model ağırlıkları
- `outputs/` → füzyon için olasılıklar:
  - `crisismmd_gorsel_{dev,test}_probs.npy`, `crisismmd_metin_{dev,test}_probs.npy` (2237 × 8)
  - `crisismmd_{dev,test}_image_ids.npy` → satır eşleşmesi için; iki modelin satır sırası aynı
  - `aider_test_probs.npy`, `aider_test_labels.npy`
  - `mvsa_bolunme.csv` (eğitim/dev/test bölünmesi), `mvsa_{metin,gorsel}_{dev,test}_probs.npy`, `mvsa_fusion_sonuclar.csv`, `mvsa_kaynak_katkisi_test.csv`

## Şimdiye kadarki sonuçlar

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
