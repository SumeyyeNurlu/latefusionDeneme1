"""Deneylerin ilerleme çubuğu.  Kullanım:  python -m deneyler.ilerleme  (sürekli yenilenir, Ctrl+C ile çık)"""
import glob
import os
import re
import sys
import time

import numpy as np

KOK = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SONUC = os.path.join(KOK, "outputs", "deneyler")

# (veri, deney, tohum sayısı, bir tohum için ilk tahmin sn) — zincirlerdeki gerçek çalışma sırası
PLAN = [("mvsa", "metin_distilbert", 5, 750), ("crisismmd", "metin_distilbert", 5, 1300),
        ("mvsa", "metin_bertweet", 5, 1100), ("crisismmd", "metin_bertweet", 5, 2600)]


def calisan_deneyler():
    """Şu an gerçekten çalışan 'veri:deney' süreçleri (ps çıktısından)."""
    import subprocess
    cikti = subprocess.run(["ps", "-Ao", "command"], capture_output=True, text=True).stdout
    return set(re.findall(r"deneyler\.calistir (\S+:\S+)", cikti))


def cubuk(oran, uzunluk=30):
    dolu = int(round(oran * uzunluk))
    return "█" * dolu + "░" * (uzunluk - dolu)


def sure(sn):
    sn = int(sn)
    return f"{sn // 3600} sa {sn % 3600 // 60:02d} dk" if sn >= 3600 else f"{sn // 60} dk"


def ciz():
    log = os.path.join(SONUC, "log_uzun.txt")
    metin = open(log).read() if os.path.exists(log) else ""
    bertweet_iptal = "kararı (MVSA dev farkına göre): hayir" in metin
    bertweet_karar_yok = "kararı (MVSA dev farkına göre)" not in metin
    satirlar, toplam_kalan, toplam_bitti, toplam_is = [], 0.0, 0, 0
    calisan = calisan_deneyler()
    for v, d, n, tahmin in PLAN:
        if d == "metin_bertweet" and v == "crisismmd" and bertweet_iptal:
            satirlar.append(f"  {v:9s} {d:22s} {'─' * 30}  atlandı (MVSA'da DistilBERT'ten iyi değil)")
            continue
        if d == "metin_bertweet" and v == "crisismmd" and bertweet_karar_yok:
            satirlar.append(f"  {v:9s} {d:22s} {'░' * 30} 0/{n}  MVSA sonucuna bağlı (olursa +~{sure(n * tahmin)})")
            continue
        dosyalar = glob.glob(os.path.join(SONUC, v, d, "tohum*.npz"))
        bitti = len(dosyalar)
        sureler = [float(np.load(f)["sure_sn"]) for f in dosyalar]
        tohum_sn = np.mean(sureler) if sureler else tahmin
        kalan = (n - bitti) * tohum_sn
        durum = "✓ bitti" if bitti >= n else ("◀ çalışıyor" if f"{v}:{d}" in calisan else "  sırada")
        satirlar.append(f"  {v:9s} {d:22s} {cubuk(bitti / n)} {bitti}/{n}  {durum}"
                        + (f"  (~{sure(kalan)})" if bitti < n else ""))
        toplam_kalan += kalan
        toplam_bitti += bitti
        toplam_is += n
    print("\033[2J\033[H", end="")
    print(f"DENEY İLERLEMESİ   {time.strftime('%H:%M:%S')}\n")
    print("\n".join(satirlar))
    print(f"\n  GENEL  {cubuk(toplam_bitti / toplam_is, 40)} {toplam_bitti}/{toplam_is} tekrar")
    bitis = time.strftime("%H:%M", time.localtime(time.time() + toplam_kalan))
    print(f"  Tahmini kalan: {sure(toplam_kalan)}  →  bitiş ≈ {bitis}" if toplam_kalan else "  Hepsi bitti ✓")
    kayitlar = []
    for ad in ("log_hizli.txt", "log_uzun.txt"):
        yol = os.path.join(SONUC, ad)
        if os.path.exists(yol):
            kayitlar += [(s[1:6], i, s) for i, s in enumerate(open(yol).read().splitlines())
                         if re.match(r"^\[\d\d:\d\d\]", s)]
    if kayitlar:
        son = [s for *_, s in sorted(kayitlar)][-2:]
        if son:
            print("\n  Son kayıtlar:\n    " + "\n    ".join(son))
    print("\n  (her 20 saniyede yenilenir, çıkmak için Ctrl+C)")


if __name__ == "__main__":
    try:
        while True:
            ciz()
            if "--bir-kez" in sys.argv:
                break
            time.sleep(20)
    except KeyboardInterrupt:
        pass
