"""Geç füzyon yöntemleri, istatistiksel karşılaştırma ve kalibrasyon. Bütün ayarlar doğrulama setinde yapılır."""
import numpy as np
from scipy.optimize import minimize_scalar
from sklearn.metrics import f1_score, roc_auc_score


def makro_f1(y, p):
    return f1_score(y, np.asarray(p).argmax(1), average="macro", zero_division=0)


def agirlikli(m, g, w):
    return w * m + (1 - w) * g


def agirlik_sec(m_dev, g_dev, y_dev, adim=0.05):
    """Metin ağırlığı w ∈ [0, 1], doğrulama makro F1'e göre."""
    aday = np.round(np.arange(0, 1 + 1e-9, adim), 4)
    return float(aday[int(np.argmax([makro_f1(y_dev, agirlikli(m_dev, g_dev, w)) for w in aday]))])


def carpim(m, g, eps=1e-9):
    p = np.exp(0.5 * (np.log(m + eps) + np.log(g + eps)))
    return p / p.sum(1, keepdims=True)


def guven(p, tur):
    if tur == "max":
        return p.max(1)
    return 1 - (-(p * np.log(p + 1e-12)).sum(1)) / np.log(p.shape[1])


def uyarlanir(m, g, w0, alfa, tur):
    """Örnek başına metin ağırlığı: w0·g_m^α / (w0·g_m^α + (1−w0)·g_g^α)."""
    cm, cg = guven(m, tur) ** alfa, guven(g, tur) ** alfa
    wm = w0 * cm / (w0 * cm + (1 - w0) * cg + 1e-12)
    return wm[:, None] * m + (1 - wm)[:, None] * g


def uyarlanir_sec(m_dev, g_dev, y_dev, tur, w0_aday=np.round(np.arange(0.2, 0.81, 0.05), 2),
                  alfa_aday=(0, 0.5, 1, 1.5, 2, 3, 4)):
    return max(((makro_f1(y_dev, uyarlanir(m_dev, g_dev, w0, a, tur)), w0, a)
                for w0 in w0_aday for a in alfa_aday))[1:]


def bootstrap_fark(y, a, b, gruplar=None, tekrar=2000, tohum=0, olcut=makro_f1):
    """olcut(a) − olcut(b) farkının %95 güven aralığı.

    gruplar verilirse küme bootstrap'ı yapılır: aynı gruptaki satırlar (ör. aynı tweet'in birden fazla görseli)
    birlikte örneklenir, çünkü birbirinden bağımsız değildirler.
    """
    rng = np.random.default_rng(tohum)
    y, a, b = np.asarray(y), np.asarray(a), np.asarray(b)
    if gruplar is None:
        indeksler = [np.array([i]) for i in range(len(y))]
    else:
        gruplar = np.asarray(gruplar)
        _, ters = np.unique(gruplar, return_inverse=True)
        sirali = np.argsort(ters, kind="stable")
        sinirlar = np.flatnonzero(np.diff(ters[sirali])) + 1
        indeksler = np.split(sirali, sinirlar)
    n, farklar = len(indeksler), []
    for _ in range(tekrar):
        i = np.concatenate([indeksler[j] for j in rng.integers(0, n, n)])
        farklar.append(olcut(y[i], a[i]) - olcut(y[i], b[i]))
    return tuple(np.percentile(farklar, [2.5, 97.5]))


def anlamli_mi(aralik):
    return aralik[0] > 0 or aralik[1] < 0


# ------------------------------------------------------------------ kalibrasyon
def sicaklik_uygula(p, T):
    z = np.log(p + 1e-12) / T
    z -= z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def sicaklik_bul(p_dev, y_dev):
    kayip = lambda T: -np.log(sicaklik_uygula(p_dev, T)[np.arange(len(y_dev)), y_dev] + 1e-12).mean()
    return float(minimize_scalar(kayip, bounds=(0.05, 10), method="bounded").x)


def ece(p, y, kutu=15):
    guv, dogru, hata = p.max(1), p.argmax(1) == y, 0.0
    sinir = np.linspace(0, 1, kutu + 1)
    for alt, ust in zip(sinir[:-1], sinir[1:]):
        m = (guv > alt) & (guv <= ust)
        if m.any():
            hata += m.mean() * abs(dogru[m].mean() - guv[m].mean())
    return hata


def guven_auroc(p, y):
    return roc_auc_score(p.argmax(1) == y, p.max(1))


def ozet(degerler, basamak=3):
    """'ortalama ± standart sapma' metni."""
    d = np.asarray(degerler, dtype=float)
    return f"{d.mean():.{basamak}f} ± {d.std(ddof=1) if len(d) > 1 else 0:.{basamak}f}"
