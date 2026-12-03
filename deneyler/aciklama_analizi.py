"""Modalite düzeyinde açıklama (XAI): her füzyon kararında metnin ve görüntünün payı ve bu açıklamanın sınanması.

Kullanım:  python -m deneyler.aciklama_analizi

Füzyon: basit ortalama (füzyon analizinde ayarlı yöntemlerden ayırt edilemedi, ayar gerektirmiyor).
Açıklama: iki oyunculu kesin Shapley değeri (src/aciklama.py), taban = eğitim setindeki sınıf öncülü.

Testler
1. Sadakat (MVSA, BAĞIMSIZ kanıt): insanlar metni ve görseli ayrı etiketledi. Ortak etiket metinden geldiğinde metin payı,
   görselden geldiğindekinden yüksek olmalı (tek yönlü Mann-Whitney U, etki büyüklüğü = AUC).
Tutarlılık kontrolleri (bağımsız kanıt DEĞİL). İki oyunculu kesin Shapley'de φ_metin − φ_görüntü = v_M − v_G olur:
baskın kaynak, seçilen sınıfa daha yüksek olasılık veren modeldir ve tabandan bağımsızdır. Bu yüzden:
2. Doğru kaynak: yalnız bir modelin doğru olduğu ve füzyonun doğru karar verdiği örneklerde baskın kaynak ≈ doğru model.
3. Taban duyarlılığı: baskın kaynak her tabanda aynıdır (analitik olarak); yalnızca payların büyüklüğü biraz değişir.
4. Silme: baskın kaynağı tabanla değiştirmek kararı, diğerini değiştirmekten çok daha sık değiştirir.
"""
import os
import warnings

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu, spearmanr

from deneyler.calistir import veri_al
from deneyler.fuzyon_analizi import CIFTLER
from src.aciklama import kaynak_katkisi
from src.analiz import SONUC, deney_yukle
from src.fuzyon import ozet
from src.veri import CRISISMMD_AGREED_SINIFLAR, MVSA_SINIFLAR

CIKTI = os.path.join(SONUC, "aciklama")
W = 0.5


def tabanlar(y_eg, m_dev, g_dev, k):
    return {"sınıf öncülü": np.bincount(y_eg, minlength=k) / len(y_eg),
            "düzgün": np.full(k, 1.0 / k),
            "ortalama tahmin": 0.5 * (m_dev.mean(0) + g_dev.mean(0))}


def sadakat_mvsa(te, katki, y):
    """Doğru kararlarda insan etiketinin kaynağına göre metin payı."""
    dogru = katki.tahmin.values == y
    kaynak = np.where(te.metin_etiketi == te.gorsel_etiketi, "ikisi aynı",
                      np.where(te.etiket == te.metin_etiketi, "metinden", "görselden"))
    pay = katki.metin_payi.values
    a, b = pay[dogru & (kaynak == "metinden")], pay[dogru & (kaynak == "görselden")]
    u, p = mannwhitneyu(a, b, alternative="greater")
    return {"metinden: metin payı": a.mean(), "görselden: metin payı": b.mean(),
            "ikisi aynı: metin payı": pay[dogru & (kaynak == "ikisi aynı")].mean(),
            "n metinden": len(a), "n görselden": len(b), "AUC": u / (len(a) * len(b)), "p": p}


def dogru_kaynak(m, g, katki, y):
    pm, pg = m.argmax(1), g.argmax(1)
    secim = (((pm == y) ^ (pg == y)) & (katki.tahmin.values == y))
    baskin_metin = katki.phi_metin.values >= katki.phi_gorsel.values
    dogru_metin = pm == y
    return {"n": int(secim.sum()), "açıklama doğru kaynağı gösteriyor": float((baskin_metin == dogru_metin)[secim].mean())}


def silme(m, g, katki, taban):
    """Baskın / baskın olmayan kaynağı tabanla değiştirince kararın değişme oranı."""
    f = W * m + (1 - W) * g
    k = f.argmax(1)
    metinsiz, gorselsiz = (W * taban + (1 - W) * g).argmax(1), (W * m + (1 - W) * taban).argmax(1)
    baskin_metin = katki.phi_metin.values >= katki.phi_gorsel.values
    baskin_silinince = np.where(baskin_metin, metinsiz, gorselsiz) != k
    digeri_silinince = np.where(baskin_metin, gorselsiz, metinsiz) != k
    return {"baskın silinince karar değişimi": baskin_silinince.mean(),
            "diğeri silinince karar değişimi": digeri_silinince.mean()}


def veri_seti(v):
    eg, dv, te, k = veri_al(v)
    y = te.etiket.values
    siniflar = CRISISMMD_AGREED_SINIFLAR if v == "crisismmd" else MVSA_SINIFLAR
    M, G = deney_yukle(v, CIFTLER[v][0]), deney_yukle(v, CIFTLER[v][1])
    ozetler, sinif_paylari, katkilar = [], [], []
    for m, g in zip(M, G):
        tb = tabanlar(eg.etiket.values, m["dev"], g["dev"], k)
        katki = kaynak_katkisi(m["test"], g["test"], W, tb["sınıf öncülü"])
        katki.insert(0, "id", m["test_id"]); katki.insert(1, "tohum", m["tohum"]); katki["etiket"] = y
        katkilar.append(katki)
        satir = {"tohum": m["tohum"], "ortalama metin payı": katki.metin_payi.mean(),
                 "metin baskın oranı": (katki.phi_metin >= katki.phi_gorsel).mean()}
        satir.update(dogru_kaynak(m["test"], g["test"], katki, y))
        satir.update(silme(m["test"], g["test"], katki, tb["sınıf öncülü"]))
        for ad in ("düzgün", "ortalama tahmin"):
            diger = kaynak_katkisi(m["test"], g["test"], W, tb[ad])
            satir[f"taban '{ad}': baskın kaynak uyumu"] = ((diger.phi_metin >= diger.phi_gorsel) ==
                                                           (katki.phi_metin >= katki.phi_gorsel)).mean()
            satir[f"taban '{ad}': metin payı Spearman"] = spearmanr(diger.metin_payi, katki.metin_payi)[0]
        if v == "mvsa":
            satir.update({f"sadakat: {a}": b for a, b in sadakat_mvsa(te, katki, y).items()})
        ozetler.append(satir)
        dogru = katki.tahmin.values == y
        sinif_paylari.append({s: katki.metin_payi.values[dogru & (y == i)].mean() for i, s in enumerate(siniflar)})
    return pd.DataFrame(ozetler), pd.DataFrame(sinif_paylari), pd.concat(katkilar, ignore_index=True)


def main():
    warnings.filterwarnings("ignore")
    os.makedirs(CIKTI, exist_ok=True)
    for v in CIFTLER:
        oz, sinif, katki = veri_seti(v)
        oz.to_csv(os.path.join(CIKTI, f"{v}_ozet_tohumlar.csv"), index=False)
        sinif.to_csv(os.path.join(CIKTI, f"{v}_sinif_metin_payi.csv"), index=False)
        katki.to_csv(os.path.join(CIKTI, f"{v}_kaynak_katkisi_test.csv"), index=False)
        print(f"\n=== {v} (5 tohum; ortalama ± std) ===")
        for c in oz.columns.drop("tohum"):
            if c == "sadakat: p":
                print(f"  {c:52s} en büyük p = {oz[c].max():.2g} (tohumlar: {', '.join(f'{x:.1g}' for x in oz[c])})")
            else:
                print(f"  {c:52s} {ozet(oz[c])}")
        print("  sınıf başına metin payı (doğru kararlar):")
        for s in sinif.columns:
            print(f"    {s:44s} {ozet(sinif[s])}")


if __name__ == "__main__":
    main()
