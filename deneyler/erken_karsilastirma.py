"""Erken füzyon ile geç füzyonun adil karşılaştırması.

Kullanım:  python -m deneyler.erken_karsilastirma

Adil karşılaştırma için iki yaklaşım AYNI donuk CLIP özelliklerini kullanır:
- geç füzyon: görüntü başlığı (gorsel_donuk_clip) ve metin başlığı (metin_donuk_clip) ayrı eğitilir, olasılıkların ortalaması alınır
- erken füzyon: görüntü ve metin özellikleri birleştirilip tek sınıflandırıcıya verilir (doğrusal ya da 512 gizli birimli MLP)
Ayrıca ana sistem (ince ayarlı metin modeli + CLIP, basit ortalama) referans olarak verilir.
Anlamlılık: tohum başına eşleştirilmiş küme bootstrap'ı.
"""
import os
import warnings

import numpy as np
import pandas as pd

from deneyler.calistir import veri_al
from deneyler.fuzyon_analizi import CIFTLER, agirlikli_f1
from src.analiz import SONUC, deney_yukle
from src.fuzyon import anlamli_mi, bootstrap_fark, makro_f1, ozet

CIKTI = os.path.join(SONUC, "fuzyon")


def veri_seti(v, tekrar=2000):
    _, _, te, _ = veri_al(v)
    y = te.etiket.values
    gruplar = te.tweet_id.astype(str).values if v == "crisismmd" else te.grup.values
    Y = {d: deney_yukle(v, d) for d in ("gorsel_donuk_clip", "metin_donuk_clip", "erken_clip", "erken_clip_mlp",
                                        CIFTLER[v][0])}
    satirlar, testler = [], []
    for t in range(5):
        g, mc = Y["gorsel_donuk_clip"][t]["test"], Y["metin_donuk_clip"][t]["test"]
        for d in Y:
            assert (Y[d][t]["test_id"] == Y["gorsel_donuk_clip"][t]["test_id"]).all() and Y[d][t]["tohum"] == t
        tahmin = {"görüntü (CLIP)": g, "metin (CLIP, donuk)": mc,
                  "erken füzyon (doğrusal)": Y["erken_clip"][t]["test"],
                  "erken füzyon (MLP)": Y["erken_clip_mlp"][t]["test"],
                  "geç füzyon (aynı CLIP özellikleri)": 0.5 * (g + mc),
                  f"geç füzyon (ana sistem: {CIFTLER[v][0]} + CLIP)": 0.5 * (g + Y[CIFTLER[v][0]][t]["test"])}
        for ad, p in tahmin.items():
            satirlar.append({"tohum": t, "yöntem": ad, "test makro F1": makro_f1(y, p), "test ağırlıklı F1": agirlikli_f1(y, p)})
        gec = tahmin["geç füzyon (aynı CLIP özellikleri)"]
        for ad in ("erken füzyon (doğrusal)", "erken füzyon (MLP)"):
            for olcut_ad, olcut in (("makro F1", makro_f1), ("ağırlıklı F1", agirlikli_f1)):
                ga = bootstrap_fark(y, gec, tahmin[ad], gruplar=gruplar, tekrar=tekrar, tohum=t, olcut=olcut)
                testler.append({"tohum": t, "karşılaştırma": f"geç (aynı özellik) − {ad} [{olcut_ad}]",
                                "fark": olcut(y, gec) - olcut(y, tahmin[ad]), "GA alt": ga[0], "GA üst": ga[1],
                                "anlamlı": anlamli_mi(ga), "geç daha iyi": ga[0] > 0, "erken daha iyi": ga[1] < 0})
    return pd.DataFrame(satirlar), pd.DataFrame(testler)


def main():
    warnings.filterwarnings("ignore")
    os.makedirs(CIKTI, exist_ok=True)
    for v in CIFTLER:
        sonuc, testler = veri_seti(v)
        sonuc.to_csv(os.path.join(CIKTI, f"{v}_erken_tohumlar.csv"), index=False)
        testler.to_csv(os.path.join(CIKTI, f"{v}_erken_anlamlilik.csv"), index=False)
        sira = list(dict.fromkeys(sonuc["yöntem"]))
        tablo = sonuc.groupby("yöntem", sort=False).agg(**{"test makro F1": ("test makro F1", ozet),
                                                           "test ağırlıklı F1": ("test ağırlıklı F1", ozet)}).loc[sira]
        tablo.to_csv(os.path.join(CIKTI, f"{v}_erken_ozet.csv"))
        print(f"\n=== {v} ===\n{tablo.to_string()}\n")
        for ad, d in testler.groupby("karşılaştırma", sort=False):
            print(f"  {ad:62s} fark {ozet(d['fark'])} | geç anlamlı iyi {int(d['geç daha iyi'].sum())}/5,"
                  f" erken anlamlı iyi {int(d['erken daha iyi'].sum())}/5")


if __name__ == "__main__":
    main()
