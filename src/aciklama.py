"""Modalite düzeyinde açıklama: iki oyunculu kesin Shapley değeri ve sadakat testleri."""
import numpy as np
import pandas as pd


def kaynak_katkisi(m, g, w, taban):
    """Ağırlıklı ortalama füzyonunun her kararı için metin ve görüntünün Shapley katkısı.

    v(∅)   = taban[k]           (kaynak yokken seçilen sınıfa verilen olasılık; ör. sınıf öncülü)
    v(M)   = metin olasılığı,  v(G) = görüntü olasılığı,  v(MG) = füzyon olasılığı
    φ_M = ½[(v_M − v_∅) + (v_MG − v_G)],   φ_G = ½[(v_G − v_∅) + (v_MG − v_M)]
    taban: (K,) vektör ya da (N, K) matris (örneğe özel taban).
    """
    m, g = np.atleast_2d(m), np.atleast_2d(g)
    f = w * m + (1 - w) * g
    k = f.argmax(1)
    i = np.arange(len(k))
    taban = np.asarray(taban)
    v0 = taban[k] if taban.ndim == 1 else taban[i, k]
    vm, vg, vmg = m[i, k], g[i, k], f[i, k]
    phi_m = 0.5 * ((vm - v0) + (vmg - vg))
    phi_g = 0.5 * ((vg - v0) + (vmg - vm))
    pm, pg = np.clip(phi_m, 0, None), np.clip(phi_g, 0, None)
    return pd.DataFrame({"tahmin": k, "fuzyon_olasilik": vmg, "phi_metin": phi_m, "phi_gorsel": phi_g,
                         "metin_payi": pm / (pm + pg + 1e-12)})


def tabanlar(y_dev, m_dev, g_dev, k):
    """Duyarlılık analizi için farklı 'kaynak yok' tabanları."""
    oncul = np.bincount(y_dev, minlength=k) / len(y_dev)
    return {"sınıf öncülü": oncul,
            "düzgün": np.full(k, 1.0 / k),
            "ortalama tahmin": 0.5 * (m_dev.mean(0) + g_dev.mean(0))}
