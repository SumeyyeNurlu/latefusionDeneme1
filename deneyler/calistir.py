"""Tek kaynaklı model deneylerini çalıştırır; her (veri, deney, tohum) sonucu ayrı dosyaya yazılır.

Yarıda kalırsa yeniden çalıştırmak yeterli: tamamlanmış sonuçlar atlanır.

Kullanım:
    python -m deneyler.calistir hizli          # donuk özellik + doğrusal başlık (3 omurga × 3 veri) ve MVSA metin
    python -m deneyler.calistir <grup adı>     # aşağıdaki GRUPLAR sözlüğüne bakın
    python -m deneyler.calistir liste          # tanımlı deneyler ve durumları

Sonuçlar: outputs/deneyler/<veri>/<deney>/tohum<t>.npz  (dev ve test olasılıkları, id'ler, öğrenme eğrisi)
"""
import json
import os
import sys
import time

import numpy as np

KOK = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, KOK)
os.chdir(KOK)
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
os.environ.setdefault("HF_HUB_OFFLINE", "0")

from src import veri  # noqa: E402
from src import egitim  # noqa: E402

SONUC = os.path.join(KOK, "outputs", "deneyler")
TOHUMLAR_5 = [0, 1, 2, 3, 4]
TOHUMLAR_3 = [0, 1, 2]


def veri_al(ad):
    """(egitim, dev, test) DataFrame üçlüsü ve sınıf sayısı."""
    if ad == "crisismmd":                       # standart 'agreed label' bölünmesi, 5 sınıf
        df = veri.crisismmd_agreed_yukle()
        k = len(veri.CRISISMMD_AGREED_SINIFLAR)
    elif ad == "crisismmd_tum":                 # HF 'humanitarian' bölünmesi, 8 sınıf (etiketin anlamı belgelenmemiş)
        df = veri.crisismmd_yukle()
        k = len(veri.CRISISMMD_SINIFLAR)
    else:
        df = veri.bolunme_yukle(ad)
        k = len(veri.MVSA_SINIFLAR if ad == "mvsa" else veri.AIDER_SINIFLAR)
    parca = {b: df[df.bolum == b].reset_index(drop=True) for b in ("egitim", "dev", "test")}
    return parca["egitim"], parca["dev"], parca["test"], k


def _ozellikler(yollar, omurga):
    """CrisisMMD görselleri için önce tüm HF bölünmesinin önbelleğe alınmış özelliklerini kullan (alt küme)."""
    if all("data_image" in p for p in yollar):
        tum = veri.crisismmd_yukle()
        tum_yollar = list(tum.gorsel)
        X = egitim.gorsel_ozellik_cikar(tum_yollar, omurga)
        sira = {p: i for i, p in enumerate(tum_yollar)}
        return X[[sira[p] for p in yollar]]
    return egitim.gorsel_ozellik_cikar(yollar, omurga)


def donuk(omurga, agirlik="sqrt"):
    def f(eg, dv, te, k, tohum):
        yollar = list(eg.gorsel) + list(dv.gorsel) + list(te.gorsel)
        X = _ozellikler(yollar, omurga)
        a, b = len(eg), len(eg) + len(dv)
        return egitim.dogrusal_egit(X[:a], eg.etiket.values, X[a:b], dv.etiket.values, X[b:], k, tohum, agirlik=agirlik)
    return f


def _bol(X, eg, dv):
    a, b = len(eg), len(eg) + len(dv)
    return X[:a], X[a:b], X[b:]


def metin_donuk_clip():
    """CLIP metin kodlayıcısı (donuk) + doğrusal başlık."""
    def f(eg, dv, te, k, tohum):
        X_eg, X_dv, X_te = _bol(egitim.metin_ozellik_cikar(list(eg.metin) + list(dv.metin) + list(te.metin)), eg, dv)
        return egitim.dogrusal_egit(X_eg, eg.etiket.values, X_dv, dv.etiket.values, X_te, k, tohum)
    return f


def erken_clip(gizli=0):
    """Erken füzyon: CLIP görüntü ve metin özellikleri birleştirilip tek sınıflandırıcıya verilir."""
    def f(eg, dv, te, k, tohum):
        G = _ozellikler(list(eg.gorsel) + list(dv.gorsel) + list(te.gorsel), "clip")
        M = egitim.metin_ozellik_cikar(list(eg.metin) + list(dv.metin) + list(te.metin))
        X_eg, X_dv, X_te = _bol(np.hstack([G, M]), eg, dv)
        return egitim.dogrusal_egit(X_eg, eg.etiket.values, X_dv, dv.etiket.values, X_te, k, tohum, gizli=gizli)
    return f


def metin(model_adi, agirlik="sqrt", maks_epoch=10, sabir=2, lr=2e-5):
    def f(eg, dv, te, k, tohum):
        return egitim.metin_modeli_egit(eg, dv, te, k, tohum, model_adi=model_adi, agirlik=agirlik,
                                        maks_epoch=maks_epoch, sabir=sabir, lr=lr)
    return f


def ince_ayar(omurga, agirlik="sqrt", maks_epoch=30, sabir=5, lr=3e-4):
    def f(eg, dv, te, k, tohum):
        return egitim.cnn_ince_ayar(eg, dv, te, k, tohum, omurga=omurga, agirlik=agirlik, maks_epoch=maks_epoch,
                                    sabir=sabir, lr=lr)
    return f


# (veri, deney adı) -> (fonksiyon, tohumlar)
DENEYLER = {}
for v in ("crisismmd", "crisismmd_tum", "mvsa", "aider"):
    for o in ("resnet18", "resnet50", "clip"):
        DENEYLER[(v, f"gorsel_donuk_{o}")] = (donuk(o), TOHUMLAR_5)
    for a in ("yok", "ters"):                                   # sınıf ağırlığı ablasyonu
        DENEYLER[(v, f"gorsel_donuk_resnet18_agirlik-{a}")] = (donuk("resnet18", a), TOHUMLAR_5)
for v, t in (("mvsa", TOHUMLAR_5), ("crisismmd", TOHUMLAR_5)):
    DENEYLER[(v, "metin_distilbert")] = (metin("distilbert-base-uncased"), t)
    DENEYLER[(v, "metin_bertweet")] = (metin("vinai/bertweet-base"), t)
for v in ("crisismmd", "mvsa"):                              # erken füzyon karşılaştırması (aynı donuk CLIP özellikleri)
    DENEYLER[(v, "metin_donuk_clip")] = (metin_donuk_clip(), TOHUMLAR_5)
    DENEYLER[(v, "erken_clip")] = (erken_clip(), TOHUMLAR_5)
    DENEYLER[(v, "erken_clip_mlp")] = (erken_clip(gizli=512), TOHUMLAR_5)
DENEYLER[("aider", "gorsel_ince_resnet18")] = (ince_ayar("resnet18"), TOHUMLAR_5)
DENEYLER[("aider", "gorsel_ince_resnet50")] = (ince_ayar("resnet50"), TOHUMLAR_3)
DENEYLER[("mvsa", "gorsel_ince_resnet50")] = (ince_ayar("resnet50", lr=1e-4), TOHUMLAR_3)
DENEYLER[("crisismmd", "gorsel_ince_resnet50")] = (ince_ayar("resnet50", lr=1e-4, sabir=3), TOHUMLAR_3)

GRUPLAR = {
    "hizli": [k for k in DENEYLER if k[1].startswith("gorsel_donuk")] + [("mvsa", "metin_distilbert"), ("mvsa", "metin_bertweet")],
    "aider_ince": [("aider", "gorsel_ince_resnet18"), ("aider", "gorsel_ince_resnet50")],
    "crisismmd_donuk": [k for k in DENEYLER if k[0] == "crisismmd" and k[1].startswith("gorsel_donuk")],
    "crisismmd_metin": [("crisismmd", "metin_distilbert"), ("crisismmd", "metin_bertweet")],
    "erken": [k for k in DENEYLER if k[1] in ("metin_donuk_clip", "erken_clip", "erken_clip_mlp")],
    "ince_buyuk": [("mvsa", "gorsel_ince_resnet50"), ("crisismmd", "gorsel_ince_resnet50")],
}


def sonuc_yolu(v, d, t):
    return os.path.join(SONUC, v, d, f"tohum{t}.npz")


def calistir(anahtarlar):
    onbellek = {}
    for v, d in anahtarlar:
        fonk, tohumlar = DENEYLER[(v, d)]
        for t in tohumlar:
            yol = sonuc_yolu(v, d, t)
            if os.path.exists(yol):
                continue
            if v not in onbellek:
                onbellek[v] = veri_al(v)
            eg, dv, te, k = onbellek[v]
            t0 = time.time()
            s = fonk(eg, dv, te, k, t)
            os.makedirs(os.path.dirname(yol), exist_ok=True)
            np.savez_compressed(yol, dev=s["dev"], test=s["test"], dev_id=np.array(dv.id.astype(str).tolist(), dtype=str),
                                test_id=np.array(te.id.astype(str).tolist(), dtype=str), egri=json.dumps(s["egri"]),
                                en_iyi_epoch=s["en_iyi_epoch"], sure_sn=time.time() - t0)
            f1 = egitim.makro_f1(te.etiket.values, s["test"])
            print(f"[{time.strftime('%H:%M')}] {v:9s} {d:34s} tohum {t}: en iyi epoch {s['en_iyi_epoch']:3d} | "
                  f"test makro F1 {f1:.4f} | {time.time() - t0:.0f} sn", flush=True)


if __name__ == "__main__":
    hedef = sys.argv[1] if len(sys.argv) > 1 else "liste"
    if hedef == "liste":
        for (v, d), (_, ts) in DENEYLER.items():
            n = sum(os.path.exists(sonuc_yolu(v, d, t)) for t in ts)
            print(f"{v:9s} {d:34s} {n}/{len(ts)}")
    else:
        calistir(GRUPLAR[hedef] if hedef in GRUPLAR else [tuple(hedef.split(":"))])
