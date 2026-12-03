"""Model eğitimi: tohum, erken durdurma, metin modeli, görüntü özellikleri, doğrusal başlık ve CNN ince ayarı.

Bütün eğitim fonksiyonları aynı sözleşmeye uyar:
    girdi : eğitim / doğrulama / test verisi, tohum, hiperparametreler
    çıktı : {"dev": olasılıklar, "test": olasılıklar, "egri": [epoch başına kayıt], "en_iyi_epoch": int}
Model seçimi her zaman doğrulama makro F1'e göre yapılır; test setine eğitim sırasında hiç bakılmaz.
"""
import copy
import hashlib
import os
import random
import re
import time

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import f1_score

from .veri import KOK

ONBELLEK = os.path.join(KOK, "outputs", "onbellek")


def cihaz():
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def tohum_sabitle(tohum):
    random.seed(tohum)
    np.random.seed(tohum)
    torch.manual_seed(tohum)
    if torch.backends.mps.is_available():
        torch.mps.manual_seed(tohum)


def makro_f1(y, p):
    return f1_score(y, np.asarray(p).argmax(1), average="macro", zero_division=0)


def sinif_agirliklari(etiketler, k, tur="sqrt"):
    """tur: 'yok' | 'sqrt' (1/sqrt(n)) | 'ters' (1/n). Ortalama 1'e ölçeklenir."""
    if tur == "yok":
        return None
    sayim = torch.tensor(np.bincount(np.asarray(etiketler), minlength=k), dtype=torch.float32).clamp(min=1)
    w = 1.0 / (sayim.sqrt() if tur == "sqrt" else sayim)
    return w / w.mean()


class ErkenDurdurma:
    """Doğrulama skoru `sabir` epoch boyunca iyileşmezse durdurur, en iyi durumu saklar."""

    def __init__(self, sabir):
        self.sabir, self.en_iyi, self.en_iyi_epoch, self.durum, self.bekleme = sabir, -np.inf, 0, None, 0

    def adim(self, skor, epoch, model):
        if skor > self.en_iyi + 1e-6:
            self.en_iyi, self.en_iyi_epoch, self.bekleme = skor, epoch, 0
            self.durum = {k: v.detach().to("cpu").clone() for k, v in model.state_dict().items()}
            return False
        self.bekleme += 1
        return self.bekleme >= self.sabir


# ------------------------------------------------------------------ metin
BOZUK_KARAKTER = {"â€™": "'", "â€˜": "'", "â€œ": '"', "â€\x9d": '"', "â€¦": "...", "â€“": "-", "â€”": "-"}


def metin_temizle(metin):
    metin = str(metin)
    for bozuk, dogru in BOZUK_KARAKTER.items():
        metin = metin.replace(bozuk, dogru)
    metin = re.sub(r"^RT\s+@\w+:\s*", "", metin)
    metin = re.sub(r"https?://\S+", " ", metin)
    metin = re.sub(r"@\w+", "@kullanici", metin)
    metin = metin.replace("&amp;", "&")
    return re.sub(r"\s+", " ", metin).strip()


def metin_modeli_egit(egitim, dev, test, k, tohum, model_adi="distilbert-base-uncased", maks_epoch=10, sabir=2,
                      lr=2e-5, maks_uzunluk=64, agirlik="sqrt", yigin=32, isinma=0.1, kaydet=None):
    """Transformer metin sınıflandırıcısının tamamını ince ayarlar. egitim/dev/test: 'metin' ve 'etiket' sütunlu DataFrame."""
    from torch.utils.data import DataLoader
    from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

    tohum_sabitle(tohum)
    cih = cihaz()
    tok = AutoTokenizer.from_pretrained(model_adi)

    def topla(b):
        kod = tok([metin_temizle(m) for m, _ in b], padding=True, truncation=True, max_length=maks_uzunluk,
                  return_tensors="pt")
        kod["labels"] = torch.tensor([y for _, y in b])
        return kod

    def yukleyici(d, karistir, bs):
        g = torch.Generator().manual_seed(tohum)
        return DataLoader(list(zip(d.metin, d.etiket)), batch_size=bs, shuffle=karistir, collate_fn=topla, generator=g)

    eg_y, dev_y, te_y = yukleyici(egitim, True, yigin), yukleyici(dev, False, 64), yukleyici(test, False, 64)
    model = AutoModelForSequenceClassification.from_pretrained(model_adi, num_labels=k, ignore_mismatched_sizes=True).to(cih)
    w = sinif_agirliklari(egitim.etiket, k, agirlik)
    kayip_fn = nn.CrossEntropyLoss(weight=None if w is None else w.to(cih))
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    # Takvim maks_epoch'a göre kurulur; erken durdurma bunu kısaltabilir.
    zaman = get_linear_schedule_with_warmup(opt, int(isinma * maks_epoch * len(eg_y)), maks_epoch * len(eg_y))

    def olasilik(y):
        model.eval()
        P = []
        with torch.no_grad():
            for b in y:
                b.pop("labels")
                P.append(torch.softmax(model(**{a: v.to(cih) for a, v in b.items()}).logits, 1).cpu().numpy())
        return np.concatenate(P)

    ed, egri = ErkenDurdurma(sabir), []
    for ep in range(1, maks_epoch + 1):
        model.train()
        t0, toplam, gecerli, atlanan = time.time(), 0.0, 0, 0
        for b in eg_y:
            y = b.pop("labels").to(cih)
            opt.zero_grad()
            kayip = kayip_fn(model(**{a: v.to(cih) for a, v in b.items()}).logits, y)
            # Sayısal kararsızlık koruması: kayıp ya da gradyan sonlu değilse bu adım atlanır.
            # Aksi halde tek bir NaN adımı tüm ağırlıkları bozar (BERTweet'te MPS üzerinde gözlendi).
            if not torch.isfinite(kayip):
                atlanan += 1
                zaman.step()
                continue
            kayip.backward()
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            if not torch.isfinite(norm):
                opt.zero_grad()
                atlanan += 1
                zaman.step()
                continue
            opt.step()
            zaman.step()
            toplam += kayip.item()
            gecerli += 1
        if atlanan > 0.1 * len(eg_y):
            raise RuntimeError(f"epoch {ep}: {atlanan}/{len(eg_y)} adım sonlu olmayan kayıp/gradyan nedeniyle atlandı")
        f = makro_f1(dev.etiket.values, olasilik(dev_y))
        egri.append({"epoch": ep, "egitim_kaybi": toplam / max(gecerli, 1), "atlanan_adim": atlanan,
                     "dev_makro_f1": f, "sure_sn": time.time() - t0})
        if ed.adim(f, ep, model):
            break
    model.load_state_dict(ed.durum)
    if kaydet:
        os.makedirs(os.path.dirname(kaydet), exist_ok=True)
        torch.save(ed.durum, kaydet)
    return {"dev": olasilik(dev_y), "test": olasilik(te_y), "egri": egri, "en_iyi_epoch": ed.en_iyi_epoch}


# ------------------------------------------------------------------ görüntü
def _donusum(egitim_mi, ortalama=(0.485, 0.456, 0.406), sapma=(0.229, 0.224, 0.225), boyut=224):
    from torchvision import transforms
    norm = transforms.Normalize(ortalama, sapma)
    if egitim_mi:
        return transforms.Compose([transforms.RandomResizedCrop(boyut, scale=(0.7, 1.0)), transforms.RandomHorizontalFlip(),
                                   transforms.ColorJitter(0.2, 0.2, 0.2), transforms.ToTensor(), norm])
    return transforms.Compose([transforms.Resize((boyut, boyut)), transforms.ToTensor(), norm])


def omurga_kur(ad):
    """Gövde (sınıflandırma katmanı çıkarılmış) + özellik boyutu + normalizasyon değerleri."""
    from torchvision import models
    if ad == "resnet18":
        m = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
    elif ad == "resnet50":
        m = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2)
    else:
        raise ValueError(ad)
    boyut = m.fc.in_features
    m.fc = nn.Identity()
    return m, boyut, (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


def gorsel_ozellik_cikar(yollar, omurga="resnet18", yigin=64):
    """Donuk gövdeden özellik çıkarır ve önbelleğe yazar (aynı görsel listesi için bir kez hesaplanır).

    omurga: 'resnet18' | 'resnet50' | 'clip' (openai/clip-vit-base-patch32 görüntü kodlayıcısı)
    """
    from PIL import Image
    anahtar = hashlib.md5(("|".join(yollar) + omurga).encode()).hexdigest()[:16]
    yol = os.path.join(ONBELLEK, f"gorsel_{omurga}_{anahtar}.npy")
    if os.path.exists(yol):
        return np.load(yol)
    cih = cihaz()
    if omurga == "clip":
        from transformers import CLIPModel, CLIPProcessor
        model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").to(cih).eval()
        islemci = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")

        def ileri(goruntuler):
            # get_image_features'ın dönüş tipi transformers sürümüne göre değiştiği için projeksiyonu açıkça uyguluyoruz
            girdi = islemci(images=goruntuler, return_tensors="pt").to(cih)
            return model.visual_projection(model.vision_model(**girdi).pooler_output)
    else:
        model, _, ort, sap = omurga_kur(omurga)
        model = model.to(cih).eval()
        tf = _donusum(False, ort, sap)

        def ileri(goruntuler):
            return model(torch.stack([tf(g) for g in goruntuler]).to(cih))
    X = []
    with torch.no_grad():
        for i in range(0, len(yollar), yigin):
            X.append(ileri([Image.open(p).convert("RGB") for p in yollar[i:i + yigin]]).float().cpu().numpy())
    X = np.concatenate(X)
    os.makedirs(ONBELLEK, exist_ok=True)
    np.save(yol, X)
    return X


def metin_ozellik_cikar(metinler, yigin=128):
    """CLIP (openai/clip-vit-base-patch32) metin kodlayıcısının donuk özellikleri; görüntü özellikleriyle aynı uzayda (512)."""
    from transformers import CLIPModel, CLIPTokenizer
    temiz = [metin_temizle(m) for m in metinler]
    anahtar = hashlib.md5(("|".join(temiz) + "clip_metin").encode()).hexdigest()[:16]
    yol = os.path.join(ONBELLEK, f"metin_clip_{anahtar}.npy")
    if os.path.exists(yol):
        return np.load(yol)
    cih = cihaz()
    model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").to(cih).eval()
    tok = CLIPTokenizer.from_pretrained("openai/clip-vit-base-patch32")
    X = []
    with torch.no_grad():
        for i in range(0, len(temiz), yigin):
            girdi = tok(temiz[i:i + yigin], padding=True, truncation=True, max_length=77, return_tensors="pt").to(cih)
            X.append(model.text_projection(model.text_model(**girdi).pooler_output).float().cpu().numpy())
    X = np.concatenate(X)
    os.makedirs(ONBELLEK, exist_ok=True)
    np.save(yol, X)
    return X


def dogrusal_egit(X_eg, y_eg, X_dev, y_dev, X_te, k, tohum, maks_epoch=200, sabir=20, lr=1e-3, agirlik="sqrt",
                  yigin=32, standartlastir=True, gizli=0, birakma=0.3):
    """Donuk özellikler üzerinde doğrusal sınıflandırıcı (gövdesi donuk modelin son katmanına eşdeğer).

    gizli > 0 ise tek gizli katmanlı MLP (ReLU + dropout) kullanılır; erken füzyonda özellikler arası etkileşim için.
    """
    tohum_sabitle(tohum)
    X_eg, X_dev, X_te = (torch.tensor(np.asarray(x), dtype=torch.float32) for x in (X_eg, X_dev, X_te))
    ort = sap = None
    if standartlastir:
        ort, sap = X_eg.mean(0), X_eg.std(0) + 1e-6
        X_eg, X_dev, X_te = (X_eg - ort) / sap, (X_dev - ort) / sap, (X_te - ort) / sap
    y_eg_t = torch.tensor(np.asarray(y_eg))
    if gizli:
        fc = nn.Sequential(nn.Linear(X_eg.shape[1], gizli), nn.ReLU(), nn.Dropout(birakma), nn.Linear(gizli, k))
    else:
        fc = nn.Linear(X_eg.shape[1], k)
    w = sinif_agirliklari(y_eg, k, agirlik)
    kayip_fn = nn.CrossEntropyLoss(weight=w)
    opt = torch.optim.Adam(fc.parameters(), lr=lr)
    olasilik = lambda X: torch.softmax(fc(X), 1).detach().numpy()
    ed, egri = ErkenDurdurma(sabir), []
    for ep in range(1, maks_epoch + 1):
        fc.train()
        g = torch.Generator().manual_seed(tohum * 1000 + ep)
        toplam = 0.0
        for i in torch.randperm(len(X_eg), generator=g).split(yigin):
            opt.zero_grad()
            kayip = kayip_fn(fc(X_eg[i]), y_eg_t[i])
            kayip.backward()
            opt.step()
            toplam += kayip.item() * len(i)
        fc.eval()
        f = makro_f1(y_dev, olasilik(X_dev))
        egri.append({"epoch": ep, "egitim_kaybi": toplam / len(X_eg), "dev_makro_f1": f})
        if ed.adim(f, ep, fc):
            break
    fc.load_state_dict(ed.durum)
    fc.eval()
    # model ve ölçek yalnızca arayüz için kaydedilir; deney sonuç dosyalarına yazılmaz
    return {"dev": olasilik(X_dev), "test": olasilik(X_te), "egri": egri, "en_iyi_epoch": ed.en_iyi_epoch,
            "model": fc, "olcek": (ort, sap)}


class _GorselVeri(torch.utils.data.Dataset):
    def __init__(self, yollar, etiketler, tf):
        self.yollar, self.etiketler, self.tf = list(yollar), list(etiketler), tf

    def __len__(self):
        return len(self.yollar)

    def __getitem__(self, i):
        from PIL import Image
        return self.tf(Image.open(self.yollar[i]).convert("RGB")), self.etiketler[i]


def cnn_ince_ayar(egitim, dev, test, k, tohum, omurga="resnet18", maks_epoch=30, sabir=5, lr=3e-4, agirlik="sqrt",
                  yigin=32, artirma=True, kaydet=None):
    """Gövdenin tamamını ince ayarlar (veri artırma + AdamW). egitim/dev/test: 'gorsel' ve 'etiket' sütunlu DataFrame."""
    from torch.utils.data import DataLoader
    tohum_sabitle(tohum)
    cih = cihaz()
    govde, boyut, ort, sap = omurga_kur(omurga)
    model = nn.Sequential(govde, nn.Linear(boyut, k)).to(cih)
    g = torch.Generator().manual_seed(tohum)
    eg_y = DataLoader(_GorselVeri(egitim.gorsel, egitim.etiket, _donusum(artirma, ort, sap)), batch_size=yigin,
                      shuffle=True, generator=g)
    dev_y = DataLoader(_GorselVeri(dev.gorsel, dev.etiket, _donusum(False, ort, sap)), batch_size=64)
    te_y = DataLoader(_GorselVeri(test.gorsel, test.etiket, _donusum(False, ort, sap)), batch_size=64)
    w = sinif_agirliklari(egitim.etiket, k, agirlik)
    kayip_fn = nn.CrossEntropyLoss(weight=None if w is None else w.to(cih))
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    zaman = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=maks_epoch)

    def olasilik(y):
        model.eval()
        P = []
        with torch.no_grad():
            for x, _ in y:
                P.append(torch.softmax(model(x.to(cih)), 1).cpu().numpy())
        return np.concatenate(P)

    ed, egri = ErkenDurdurma(sabir), []
    for ep in range(1, maks_epoch + 1):
        model.train()
        t0, toplam = time.time(), 0.0
        for x, y in eg_y:
            x, y = x.to(cih), y.to(cih)
            opt.zero_grad()
            kayip = kayip_fn(model(x), y)
            kayip.backward()
            opt.step()
            toplam += kayip.item()
        zaman.step()
        f = makro_f1(dev.etiket.values, olasilik(dev_y))
        egri.append({"epoch": ep, "egitim_kaybi": toplam / len(eg_y), "dev_makro_f1": f, "sure_sn": time.time() - t0})
        if ed.adim(f, ep, model):
            break
    model.load_state_dict(ed.durum)
    if kaydet:
        os.makedirs(os.path.dirname(kaydet), exist_ok=True)
        torch.save(ed.durum, kaydet)
    return {"dev": olasilik(dev_y), "test": olasilik(te_y), "egri": egri, "en_iyi_epoch": ed.en_iyi_epoch}
