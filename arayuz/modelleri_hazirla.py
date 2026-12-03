"""Arayüzün canlı tahmin modu için tohum 0 modellerini eğitip ağırlıklarıyla kaydeder.

Deney sonuçları (outputs/deneyler) olasılıkları saklar, ağırlıkları saklamaz. Bu betik ana sistemin modellerini
(CrisisMMD: DistilBERT + CLIP, MVSA-Single: BERTweet + CLIP) aynı ayarlarla tohum 0 için yeniden eğitir ve
checkpoints/arayuz/<veri>/ altına yazar. Kayıtlı olan atlanır.

Kullanım:  python -m arayuz.modelleri_hazirla [crisismmd] [mvsa]
"""
import json
import os
import sys

import numpy as np
import torch

KOK = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, KOK)
os.chdir(KOK)
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

from deneyler.calistir import _ozellikler, veri_al  # noqa: E402
from src import egitim, veri  # noqa: E402
from src.analiz import deney_yukle  # noqa: E402

METIN_MODELI = {"crisismmd": ("metin_distilbert", "distilbert-base-uncased"),
                "mvsa": ("metin_bertweet", "vinai/bertweet-base")}
SINIFLAR = {"crisismmd": veri.CRISISMMD_AGREED_SINIFLAR, "mvsa": veri.MVSA_SINIFLAR}
KAYIT = os.path.join(KOK, "checkpoints", "arayuz")


def hazirla(v, tohum=0):
    klasor = os.path.join(KAYIT, v)
    os.makedirs(klasor, exist_ok=True)
    eg, dv, te, k = veri_al(v)
    deney, model_adi = METIN_MODELI[v]

    # görüntü: donuk CLIP + doğrusal başlık (saniyeler sürer)
    X = _ozellikler(list(eg.gorsel) + list(dv.gorsel) + list(te.gorsel), "clip")
    a, b = len(eg), len(eg) + len(dv)
    s = egitim.dogrusal_egit(X[:a], eg.etiket.values, X[a:b], dv.etiket.values, X[b:], k, tohum)
    ort, sap = s["olcek"]
    torch.save({"durum": s["model"].state_dict(), "ort": ort, "sap": sap}, os.path.join(klasor, "gorsel_basligi.pt"))
    f1_g = egitim.makro_f1(te.etiket.values, s["test"])

    # metin: ince ayarlı dönüştürücü (uzun sürer)
    metin_yolu = os.path.join(klasor, "metin_modeli.pt")
    if not os.path.exists(metin_yolu):
        s_m = egitim.metin_modeli_egit(eg, dv, te, k, tohum, model_adi=model_adi, kaydet=metin_yolu)
        f1_m = egitim.makro_f1(te.etiket.values, s_m["test"])
    else:
        f1_m = None

    kayitli = deney_yukle(v, deney)[tohum]
    bilgi = {"veri": v, "siniflar": SINIFLAR[v], "metin_modeli": model_adi, "gorsel_omurga": "openai/clip-vit-base-patch32",
             "metin_agirligi": 0.5, "taban": (np.bincount(eg.etiket.values, minlength=k) / len(eg)).tolist(),
             "tohum": tohum, "test_makro_f1_gorsel": f1_g, "test_makro_f1_metin": f1_m,
             "deneydeki_test_makro_f1_metin": egitim.makro_f1(te.etiket.values, kayitli["test"])}
    eski = os.path.join(klasor, "bilgi.json")
    if f1_m is None and os.path.exists(eski):
        bilgi["test_makro_f1_metin"] = json.load(open(eski))["test_makro_f1_metin"]
    json.dump(bilgi, open(eski, "w"), ensure_ascii=False, indent=1)
    print(v, json.dumps(bilgi, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    for v in sys.argv[1:] or ["crisismmd", "mvsa"]:
        hazirla(v)
