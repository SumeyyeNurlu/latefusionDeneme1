"""Veri setlerini yükleme ve sızıntısız (grup tabanlı) bölünme."""
import hashlib
import os
import re

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

KOK = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BOLUNME_KLASORU = os.path.join(KOK, "bolunmeler")

CRISISMMD_SINIFLAR = ["affected_individuals", "infrastructure_and_utility_damage", "injured_or_dead_people",
                      "missing_or_found_people", "not_humanitarian", "other_relevant_information",
                      "rescue_volunteering_or_donation_effort", "vehicle_damage"]
# Standart çok kipli bölünme ("agreed label", Ofli vd. 2020): metin ve görsel etiketi aynı olan örnekler, 5 sınıf
CRISISMMD_AGREED_SINIFLAR = ["affected_individuals", "infrastructure_and_utility_damage", "not_humanitarian",
                             "other_relevant_information", "rescue_volunteering_or_donation_effort"]
MVSA_SINIFLAR = ["negatif", "nötr", "pozitif"]
AIDER_SINIFLAR = ["yangin", "sel", "yikim", "normal"]
AIDER_KLASOR = {"fire": 0, "flooded_areas": 1, "collapsed_building": 2, "normal": 3}   # traffic_incident dışarıda

# Gözle doğrulanmış eşik: ResNet18 özellik kosinüsü >= 0.92 olan iki görsel aynı sahne / aynı içerik
# (AIDER'da aynı videonun kareleri, MVSA'da aynı ürün fotoğrafları). 0.90 civarında artık farklı sahneler.
GORSEL_BENZERLIK_ESIGI = 0.92


def metin_normalize(t):
    """Kopya tespiti için: RT öneki, link, kullanıcı adı ve boşluk farklarını yok say."""
    t = re.sub(r"^RT\s+@\w+:\s*", "", str(t))
    t = re.sub(r"https?://\S+", "", t)
    t = re.sub(r"@\w+", "@u", t)
    return re.sub(r"\s+", " ", t).strip().lower()


def dosya_ozeti(yol):
    return hashlib.md5(open(yol, "rb").read()).hexdigest()


class BirlesimBul:
    """Union-find: birbirine bağlı örnekleri aynı gruba toplar."""

    def __init__(self, n):
        self.ata = list(range(n))

    def bul(self, i):
        while self.ata[i] != i:
            self.ata[i] = self.ata[self.ata[i]]
            i = self.ata[i]
        return i

    def birlestir(self, a, b):
        a, b = self.bul(a), self.bul(b)
        if a != b:
            self.ata[b] = a

    def gruplar(self):
        return np.array([self.bul(i) for i in range(len(self.ata))])


def gruplari_olustur(n, anahtarlar=(), ozellikler=None, esik=GORSEL_BENZERLIK_ESIGI, parca=1024):
    """Aynı anahtarı paylaşan ya da görsel özellik kosinüsü >= esik olan örnekleri aynı gruba koyar.

    anahtarlar: her biri n uzunlukta liste (ör. normalize metin, dosya özeti). Aynı değer -> aynı grup.
    ozellikler: (n, d) L2-normalize özellik matrisi (isteğe bağlı).
    """
    bb = BirlesimBul(n)
    for anahtar in anahtarlar:
        ilk = {}
        for i, a in enumerate(anahtar):
            if a in ilk:
                bb.birlestir(ilk[a], i)
            else:
                ilk[a] = i
    if ozellikler is not None:
        X = np.asarray(ozellikler, dtype=np.float32)
        for bas in range(0, n, parca):
            benzer = X[bas:bas + parca] @ X.T
            for i, j in zip(*np.where(benzer >= esik)):
                if bas + i != j:
                    bb.birlestir(bas + i, j)
    return bb.gruplar()


def grup_bolunme(etiketler, gruplar, tohum=42, k=10):
    """Tabakalı grup bölünmesi: %80 eğitim / %10 doğrulama / %10 test; bir grup tek bir bölümde kalır."""
    etiketler, gruplar = np.asarray(etiketler), np.asarray(gruplar)
    katlar = list(StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=tohum).split(
        np.zeros(len(etiketler)), etiketler, gruplar))
    bolum = np.array(["egitim"] * len(etiketler), dtype=object)
    bolum[katlar[0][1]] = "test"
    bolum[katlar[1][1]] = "dev"
    return bolum


def sizinti_raporu(df, gruplar_sutunu="grup"):
    """Bölümler arasında grup paylaşımı var mı? (0 olmalı)"""
    g = df.groupby(gruplar_sutunu)["bolum"].nunique()
    return int((g > 1).sum())


# ------------------------------------------------------------------ yükleyiciler
def crisismmd_yukle():
    """Resmî (tweet düzeyinde ayrılmış) bölünme. Görseller data_image/ altında."""
    from datasets import load_dataset
    ds = load_dataset("QCRI/CrisisMMD", "humanitarian").remove_columns(["image"])
    parcalar = []
    for ad, bolum in (("train", "egitim"), ("dev", "dev"), ("test", "test")):
        d = ds[ad].to_pandas()
        parcalar.append(pd.DataFrame({"id": d.image_id, "tweet_id": d.tweet_id, "metin": d.tweet_text,
                                      "gorsel": [os.path.join(KOK, p) for p in d.image_path],
                                      "etiket": d.label.astype(int), "bolum": bolum}))
    return pd.concat(parcalar, ignore_index=True)


def crisismmd_agreed_yukle():
    """Standart 'agreed label' bölünmesi (6.126 / 998 / 955). Metin ve görsel etiketi her örnekte aynıdır.

    Etiketler bolunmeler/crisismmd_agreed_kaynak.csv dosyasından (CrisisNLP'nin agreed-label bölünmesinin iki ayrı
    Hugging Face kopyasından birleştirilip karşılaştırıldı); metin ve görsel yolu Hugging Face 'humanitarian' sürümünden.
    """
    kaynak = pd.read_csv(os.path.join(BOLUNME_KLASORU, "crisismmd_agreed_kaynak.csv"), dtype={"id": str, "tweet_id": str})
    tum = crisismmd_yukle().drop_duplicates("id")
    tum["id"] = tum["id"].astype(str)
    df = kaynak.merge(tum[["id", "metin", "gorsel", "bolum"]], on="id", suffixes=("", "_tum"))
    assert len(df) == len(kaynak) and (df.bolum == df.bolum_tum).all(), "agreed bölünme ile HF bölünmesi uyuşmuyor"
    df["etiket"] = df.label.map({a: i for i, a in enumerate(CRISISMMD_AGREED_SINIFLAR)}).astype(int)
    return df[["id", "tweet_id", "metin", "gorsel", "etiket", "bolum"]].reset_index(drop=True)


def mvsa_ham():
    """Bütün MVSA-Single örnekleri, standart kuralla ortak etiket (Xu ve Mao, 2017)."""
    klasor = os.path.join(KOK, "datasets", "MVSA_Single")
    ing = {"negative": 0, "neutral": 1, "positive": 2}
    satirlar = []
    for satir in open(os.path.join(klasor, "labelResultAll.txt"), encoding="utf-8").read().splitlines()[1:]:
        i, et = satir.split("\t")
        m, g = (ing[x] for x in et.split(","))
        if {m, g} == {0, 2}:
            continue
        ham = open(os.path.join(klasor, "data", f"{i}.txt"), "rb").read()
        try:
            metin = ham.decode("utf-8")
        except UnicodeDecodeError:
            metin = ham.decode("latin-1")
        satirlar.append({"id": int(i), "metin": metin.strip(), "gorsel": os.path.join(klasor, "data", f"{i}.jpg"),
                         "metin_etiketi": m, "gorsel_etiketi": g, "etiket": m if m == g else (g if m == 1 else m)})
    return pd.DataFrame(satirlar)


def aider_ham(normal_sayisi=520, tohum=42):
    klasor = os.path.join(KOK, "datasets", "AIDER")
    satirlar = []
    for alt, et in AIDER_KLASOR.items():
        for f in sorted(os.listdir(os.path.join(klasor, alt))):
            if f.lower().endswith((".jpg", ".jpeg", ".png")):
                satirlar.append({"id": f"{alt}/{f}", "gorsel": os.path.join(klasor, alt, f), "etiket": et})
    df = pd.DataFrame(satirlar)
    normal = df[df.etiket == 3].sample(normal_sayisi, random_state=tohum)
    return pd.concat([df[df.etiket != 3], normal]).sort_values("id").reset_index(drop=True)


def bolunme_yukle(ad):
    """bolunmeler/<ad>.csv dosyasındaki kalıcı bölünmeyi ham veriyle birleştirir."""
    b = pd.read_csv(os.path.join(BOLUNME_KLASORU, f"{ad}.csv"))
    if ad == "mvsa":
        ham = mvsa_ham()
    elif ad == "aider":
        ham = aider_ham()
    else:
        raise ValueError(ad)
    df = ham.merge(b[["id", "grup", "bolum"]], on="id", how="inner")
    assert len(df) == len(b), "bölünme dosyası ile ham veri uyuşmuyor"
    return df
