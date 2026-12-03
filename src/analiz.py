"""Deney sonuçlarını (outputs/deneyler) okuyup tohumlar üzerinden özetler."""
import glob
import json
import os

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score

from .fuzyon import makro_f1, ozet
from .veri import BOLUNME_KLASORU, KOK

SONUC = os.path.join(KOK, "outputs", "deneyler")


def deney_yukle(v, d):
    """Bir deneyin bütün tohumları: [{'tohum', 'dev', 'test', 'dev_id', 'test_id', 'egri', 'en_iyi_epoch'}]."""
    out = []
    for yol in sorted(glob.glob(os.path.join(SONUC, v, d, "tohum*.npz"))):
        z = np.load(yol, allow_pickle=True)  # kendi ürettiğimiz dosyalar; ilk sürümde id'ler nesne dizisiydi
        out.append({"tohum": int(os.path.basename(yol)[5:-4]), "dev": z["dev"], "test": z["test"],
                    "dev_id": z["dev_id"], "test_id": z["test_id"], "egri": json.loads(str(z["egri"])),
                    "en_iyi_epoch": int(z["en_iyi_epoch"])})
    return out


def kopyasiz_maske(test_id, v="crisismmd"):
    """CrisisMMD: eğitimde görsel ya da metin kopyası OLMAYAN test örnekleri."""
    dosya = "crisismmd_agreed_kopya_isaretleri.csv" if v == "crisismmd" else "crisismmd_kopya_isaretleri.csv"
    isaret = pd.read_csv(os.path.join(BOLUNME_KLASORU, dosya), dtype={"id": str})
    kopya = dict(zip(isaret.id, isaret.egitimde_kopya))
    return ~np.array([kopya[i] for i in test_id], dtype=bool)


def ozet_tablo(v, deneyler, y_test, y_dev):
    satirlar = []
    for d in deneyler:
        s = deney_yukle(v, d)
        if not s:
            continue
        satir = {"deney": d, "tohum": len(s),
                 "dev makro F1": ozet([makro_f1(y_dev, x["dev"]) for x in s]),
                 "test makro F1": ozet([makro_f1(y_test, x["test"]) for x in s]),
                 "test doğruluk": ozet([accuracy_score(y_test, x["test"].argmax(1)) for x in s]),
                 "en iyi epoch": ", ".join(str(x["en_iyi_epoch"]) for x in s)}
        if v.startswith("crisismmd"):
            m = kopyasiz_maske(s[0]["test_id"], v)
            satir["test makro F1 (kopyasız)"] = ozet([makro_f1(y_test[m], x["test"][m]) for x in s])
        satirlar.append(satir)
    return pd.DataFrame(satirlar).set_index("deney")
