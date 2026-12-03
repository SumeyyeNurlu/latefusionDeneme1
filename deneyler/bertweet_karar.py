"""CrisisMMD BERTweet çalıştırılsın mı? Karar yalnızca MVSA *dev* sonuçlarına dayanır (test'e bakılmaz).

Kural: BERTweet 5 tohumun hepsinde çökmeden eğitildiyse VE dev makro F1 ortalaması DistilBERT'i
en az 0,01 geçiyorsa 'evet'. Çıkış kodu 0 = çalıştır, 1 = atla. Karar satırı log_uzun.txt'ye yazılır.
"""
import os
import sys
import time

import numpy as np

from deneyler.calistir import veri_al
from src.analiz import SONUC, deney_yukle
from src.fuzyon import makro_f1

ESIK = 0.01

_, dev, _, _ = veri_al("mvsa")
y = dict(zip(dev.id.astype(str), dev.etiket))


def dev_f1(d):
    return [makro_f1(np.array([y[i] for i in s["dev_id"]]), s["dev"]) for s in deney_yukle("mvsa", d)]


db, bt = dev_f1("metin_distilbert"), dev_f1("metin_bertweet")
cokmus = sum(f < 0.3 for f in bt)
fark = (np.mean(bt) - np.mean(db)) if bt else float("nan")
evet = len(bt) == 5 and cokmus == 0 and fark >= ESIK
satir = (f"[{time.strftime('%H:%M')}] CrisisMMD BERTweet kararı (MVSA dev farkına göre): {'evet' if evet else 'hayir'}"
         f" | DistilBERT dev {np.mean(db):.4f}, BERTweet dev {np.mean(bt) if bt else float('nan'):.4f}"
         f" ({len(bt)} tohum, {cokmus} çökmüş), fark {fark:+.4f}, eşik {ESIK}")
print(satir)
with open(os.path.join(SONUC, "log_uzun.txt"), "a") as f:
    f.write(satir + "\n")
sys.exit(0 if evet else 1)
