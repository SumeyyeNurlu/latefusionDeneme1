"""Geç füzyon: çok tohumlu metin ve görüntü modellerinin birleştirilmesi.

Kullanım:  python -m deneyler.fuzyon_analizi

- Tohum eşleştirme: metin tohumu t ile görüntü tohumu t birleştirilir → 5 bağımsız füzyon sonucu (ortalama ± std).
- Bütün ayarlar (ağırlık, uyarlanır parametreler, yığınlama) yalnızca dev setinde seçilir; test bir kez değerlendirilir.
- Anlamlılık: her tohumda eşleştirilmiş küme bootstrap'ı (CrisisMMD: aynı tweet'in görselleri, MVSA: kopya grupları birlikte).
- Hangi metin modelinin kullanılacağı önceden konan kurala göre seçildi (dev farkı ≥ 0,01 değilse daha basit model):
  CrisisMMD → DistilBERT, MVSA → BERTweet. Görüntü tarafında CLIP her veri setinde dev'de açık ara en iyisi.
"""
import json
import os
import warnings

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold

from deneyler.calistir import veri_al
from src.analiz import SONUC, deney_yukle
from src.fuzyon import (agirlik_sec, agirlikli, anlamli_mi, bootstrap_fark, carpim, makro_f1, ozet, uyarlanir,
                        uyarlanir_sec)

CIFTLER = {"crisismmd": ("metin_distilbert", "gorsel_donuk_clip"),
           "mvsa": ("metin_bertweet", "gorsel_donuk_clip")}
CIKTI = os.path.join(SONUC, "fuzyon")


def agirlikli_f1(y, p):
    """Sınıf büyüklüğüyle ağırlıklı F1: çok küçük sınıfların (ör. CrisisMMD'de 9 test örneği) etkisini dengeler."""
    return f1_score(y, np.asarray(p).argmax(1), average="weighted", zero_division=0)


def yiginlama(m_dev, g_dev, y_dev, m_te, g_te, tohum):
    """Lojistik regresyon (log-olasılıklar üzerinde); C değeri dev üzerinde 5 katlı çapraz doğrulamayla seçilir."""
    X_dev = np.log(np.hstack([m_dev, g_dev]) + 1e-9)
    X_te = np.log(np.hstack([m_te, g_te]) + 1e-9)
    kat = StratifiedKFold(5, shuffle=True, random_state=tohum)
    en_iyi = None
    for C in (0.01, 0.03, 0.1, 0.3, 1, 3, 10):
        tah = np.zeros_like(m_dev)
        for a, b in kat.split(X_dev, y_dev):
            lr = LogisticRegression(C=C, max_iter=2000, class_weight="balanced").fit(X_dev[a], y_dev[a])
            tah[b] = lr.predict_proba(X_dev[b])
        skor = makro_f1(y_dev, tah)
        if en_iyi is None or skor > en_iyi[0]:
            en_iyi = (skor, C)
    lr = LogisticRegression(C=en_iyi[1], max_iter=2000, class_weight="balanced").fit(X_dev, y_dev)
    return lr.predict_proba(X_te), en_iyi[1]


def tohum_fuzyonu(m, g, y_dev, y_te):
    """Bir tohum çifti için bütün yöntemlerin test olasılıkları ve dev'de seçilen ayarlar."""
    w = agirlik_sec(m["dev"], g["dev"], y_dev)
    ayar = {"agirlik_metin": w}
    tahmin = {"metin": m["test"], "görüntü": g["test"],
              "basit ortalama": agirlikli(m["test"], g["test"], 0.5),
              "ağırlıklı ortalama": agirlikli(m["test"], g["test"], w),
              "çarpım": carpim(m["test"], g["test"])}
    for tur, ad in (("max", "uyarlanır (en yüksek olasılık)"), ("entropi", "uyarlanır (entropi)")):
        w0, alfa = uyarlanir_sec(m["dev"], g["dev"], y_dev, tur)
        tahmin[ad] = uyarlanir(m["test"], g["test"], w0, alfa, tur)
        ayar[f"uyarlanir_{tur}"] = {"w0": float(w0), "alfa": float(alfa)}
    tahmin["yığınlama (lojistik regresyon)"], ayar["yiginlama_C"] = yiginlama(
        m["dev"], g["dev"], y_dev, m["test"], g["test"], m["tohum"])
    # en iyi tek model dev'e göre seçilir (test'e bakılmaz)
    ayar["en_iyi_tek"] = "metin" if makro_f1(y_dev, m["dev"]) >= makro_f1(y_dev, g["dev"]) else "görüntü"
    return tahmin, ayar


def tamamlayicilik(y, m, g, f):
    """Çelişki analizi: iki model ne sıklıkla ayrışıyor, ayrıştığında füzyon doğru tarafı seçiyor mu?"""
    pm, pg, pf = m.argmax(1), g.argmax(1), f.argmax(1)
    tek_dogru = (pm == y) ^ (pg == y)
    return {"çelişki oranı": float((pm != pg).mean()),
            "kâhin doğruluğu (en az biri doğru)": float(((pm == y) | (pg == y)).mean()),
            "tek kaynak doğruyken füzyonun doğru seçimi": float((pf[tek_dogru] == y[tek_dogru]).mean()),
            "tek kaynak doğruyken metnin doğru oranı": float((pm[tek_dogru] == y[tek_dogru]).mean())}


def veri_seti(v, tekrar=2000):
    _, dv, te, _ = veri_al(v)
    y_dev, y_te = dv.etiket.values, te.etiket.values
    gruplar = te.tweet_id.astype(str).values if v == "crisismmd" else te.grup.values
    M, G = deney_yukle(v, CIFTLER[v][0]), deney_yukle(v, CIFTLER[v][1])
    assert [s["tohum"] for s in M] == [s["tohum"] for s in G]
    satirlar, testler, ayarlar, tamam = [], [], [], []
    for m, g in zip(M, G):
        assert (m["test_id"] == g["test_id"]).all() and (m["dev_id"] == g["dev_id"]).all()
        tahmin, ayar = tohum_fuzyonu(m, g, y_dev, y_te)
        ayarlar.append({"tohum": m["tohum"], **ayar})
        for yontem, p in tahmin.items():
            satirlar.append({"tohum": m["tohum"], "yöntem": yontem, "test makro F1": makro_f1(y_te, p),
                             "test ağırlıklı F1": agirlikli_f1(y_te, p),
                             "test doğruluk": accuracy_score(y_te, p.argmax(1))})
        tek = tahmin[ayar["en_iyi_tek"]]
        for ad, a, b in (("ağırlıklı ortalama − en iyi tek model", tahmin["ağırlıklı ortalama"], tek),
                         ("basit ortalama − en iyi tek model", tahmin["basit ortalama"], tek),
                         ("uyarlanır (entropi) − ağırlıklı ortalama", tahmin["uyarlanır (entropi)"],
                          tahmin["ağırlıklı ortalama"]),
                         ("yığınlama − ağırlıklı ortalama", tahmin["yığınlama (lojistik regresyon)"],
                          tahmin["ağırlıklı ortalama"])):
            ga = bootstrap_fark(y_te, a, b, gruplar=gruplar, tekrar=tekrar, tohum=m["tohum"])
            testler.append({"tohum": m["tohum"], "karşılaştırma": ad, "fark": makro_f1(y_te, a) - makro_f1(y_te, b),
                            "GA alt": ga[0], "GA üst": ga[1], "anlamlı": anlamli_mi(ga)})
        # dayanıklılık: ana karşılaştırma ağırlıklı F1 ile de
        a, b = tahmin["basit ortalama"], tek
        ga = bootstrap_fark(y_te, a, b, gruplar=gruplar, tekrar=tekrar, tohum=m["tohum"], olcut=agirlikli_f1)
        testler.append({"tohum": m["tohum"], "karşılaştırma": "basit ortalama − en iyi tek model (ağırlıklı F1)",
                        "fark": agirlikli_f1(y_te, a) - agirlikli_f1(y_te, b),
                        "GA alt": ga[0], "GA üst": ga[1], "anlamlı": anlamli_mi(ga)})
        tamam.append(tamamlayicilik(y_te, m["test"], g["test"], tahmin["ağırlıklı ortalama"]))
    return pd.DataFrame(satirlar), pd.DataFrame(testler), ayarlar, pd.DataFrame(tamam)


def main():
    warnings.filterwarnings("ignore")
    os.makedirs(CIKTI, exist_ok=True)
    for v in CIFTLER:
        sonuc, testler, ayarlar, tamam = veri_seti(v)
        sonuc.to_csv(os.path.join(CIKTI, f"{v}_tohumlar.csv"), index=False)
        testler.to_csv(os.path.join(CIKTI, f"{v}_anlamlilik.csv"), index=False)
        tamam.to_csv(os.path.join(CIKTI, f"{v}_tamamlayicilik.csv"), index=False)
        json.dump(ayarlar, open(os.path.join(CIKTI, f"{v}_ayarlar.json"), "w"), ensure_ascii=False, indent=1)
        sira = list(dict.fromkeys(sonuc["yöntem"]))
        tablo = sonuc.groupby("yöntem", sort=False).agg(
            **{"test makro F1": ("test makro F1", ozet), "test ağırlıklı F1": ("test ağırlıklı F1", ozet),
               "test doğruluk": ("test doğruluk", ozet)}).loc[sira]
        tablo.to_csv(os.path.join(CIKTI, f"{v}_ozet.csv"))
        print(f"\n=== {v}: {CIFTLER[v][0]} + {CIFTLER[v][1]} ===")
        print(tablo.to_string())
        print("\nAnlamlılık (tohum başına küme bootstrap, %95 GA):")
        for ad, d in testler.groupby("karşılaştırma", sort=False):
            print(f"  {ad:45s} fark {ozet(d['fark'])}  anlamlı: {int(d['anlamlı'].sum())}/{len(d)} tohum"
                  f"  (GA'lar: {', '.join(f'[{a:+.3f}, {b:+.3f}]' for a, b in zip(d['GA alt'], d['GA üst']))})")
        print("\nTamamlayıcılık (tohum ortalaması):")
        for k, d in tamam.mean().items():
            print(f"  {k:45s} {d:.3f}")
        print("  dev'de seçilen metin ağırlıkları:", [a["agirlik_metin"] for a in ayarlar],
              "| en iyi tek model:", sorted({a["en_iyi_tek"] for a in ayarlar}))


if __name__ == "__main__":
    main()
