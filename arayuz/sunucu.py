"""Açıklanabilir geç füzyon karar destek arayüzü (yalnızca Python standart kütüphanesi + proje bağımlılıkları).

İki mod:
  1. Test örnekleri: tezde raporlanan modellerin (tohum 0) kayıtlı olasılıklarıyla test kümesini gezme. Ek eğitim gerekmez.
  2. Yeni örnek: kullanıcının girdiği metin ve/veya görüntü için canlı tahmin. Önce
     `python -m arayuz.modelleri_hazirla` ile modeller kaydedilmelidir. Tek kaynak verilirse karar yalnızca o
     kaynaktan verilir (geç füzyonun eksik kaynağa dayanıklılığı).

Kullanım:  python -m arayuz.sunucu [port]      → http://127.0.0.1:8765
"""
import base64
import io
import json
import mimetypes
import os
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

# Veri ve modeller önbellekten okunur: internete istek atılmaz, uyarı ve ilerleme çubukları gizlenir.
for _k, _d in {"HF_HUB_OFFLINE": "1", "HF_DATASETS_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
               "TRANSFORMERS_VERBOSITY": "error", "HF_DATASETS_VERBOSITY": "error",
               "HF_HUB_DISABLE_PROGRESS_BARS": "1", "TQDM_DISABLE": "1"}.items():
    os.environ.setdefault(_k, _d)

import numpy as np
import datasets

datasets.utils.logging.set_verbosity_error()

KOK = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, KOK)
os.chdir(KOK)
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

from deneyler.calistir import veri_al  # noqa: E402
from src.aciklama import kaynak_katkisi  # noqa: E402
from src.analiz import deney_yukle  # noqa: E402

BURASI = os.path.dirname(os.path.abspath(__file__))
KAYIT = os.path.join(KOK, "checkpoints", "arayuz")
VERI = {
    "crisismmd": {"ad": "CrisisMMD (afet tweet'leri)", "metin_deneyi": "metin_distilbert", "metin_adi": "DistilBERT",
                  "siniflar": ["Etkilenen bireyler", "Altyapı ve hizmet hasarı", "İnsani yardımla ilgisiz",
                               "Diğer ilgili bilgiler", "Kurtarma, gönüllülük, bağış"]},
    "mvsa": {"ad": "MVSA-Single (tweet duygusu)", "metin_deneyi": "metin_bertweet", "metin_adi": "BERTweet",
             "siniflar": ["Negatif", "Nötr", "Pozitif"]},
}
W = 0.5          # ana sistem: basit ortalama
_kilit = threading.Lock()
_onbellek = {}


def _yuvarla(a, n=4):
    return np.round(np.asarray(a, dtype=float), n).tolist()


def acikla(m, g, taban):
    """Tek örnek için füzyon ve kaynak katkısı. m ya da g None ise karar tek kaynaktan verilir."""
    if m is None or g is None:
        p = np.asarray(g if m is None else m)
        k = int(p.argmax())
        katki = round(float(p[k] - taban[k]), 4)
        return {"fuzyon": _yuvarla(p), "tahmin": k, "phi_metin": 0.0 if m is None else katki,
                "phi_gorsel": katki if m is None else 0.0, "metin_payi": 0.0 if m is None else 1.0,
                "tek_kaynak": "gorsel" if m is None else "metin"}
    m, g = np.asarray(m), np.asarray(g)
    d = kaynak_katkisi(m[None], g[None], W, taban).iloc[0]
    return {"fuzyon": _yuvarla(W * m + (1 - W) * g), "tahmin": int(d.tahmin), "phi_metin": round(float(d.phi_metin), 4),
            "phi_gorsel": round(float(d.phi_gorsel), 4), "metin_payi": round(float(d.metin_payi), 4), "tek_kaynak": None}


def test_verisi(v):
    """Test kümesi + tezdeki modellerin tohum 0 olasılıkları (outputs/deneyler)."""
    with _kilit:
        if v in _onbellek:
            return _onbellek[v]
        eg, _, te, k = veri_al(v)
        taban = np.bincount(eg.etiket.values, minlength=k) / len(eg)
        mt = deney_yukle(v, VERI[v]["metin_deneyi"])[0]
        gt = deney_yukle(v, "gorsel_donuk_clip")[0]
        ids = list(te.id.astype(str))
        assert list(mt["test_id"]) == ids and list(gt["test_id"]) == ids, "satır eşleşmesi bozuk"
        ornekler = []
        for i, r in te.iterrows():
            a = acikla(mt["test"][i], gt["test"][i], taban)
            ornekler.append({"i": int(i), "id": ids[i], "metin": str(r.metin), "etiket": int(r.etiket),
                             "metin_olas": _yuvarla(mt["test"][i]), "gorsel_olas": _yuvarla(gt["test"][i]), **a})
        _onbellek[v] = {"df": te, "taban": taban, "ornekler": ornekler}
        return _onbellek[v]


class Canli:
    """Kaydedilmiş modellerle yeni girdi için tahmin (ilk istekte yüklenir)."""
    def __init__(self, v):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer, CLIPModel, CLIPProcessor
        from src.egitim import cihaz
        self.torch, self.cih = torch, cihaz()
        klasor = os.path.join(KAYIT, v)
        self.bilgi = json.load(open(os.path.join(klasor, "bilgi.json")))
        k = len(self.bilgi["siniflar"])
        self.tok = AutoTokenizer.from_pretrained(self.bilgi["metin_modeli"])
        self.metin = AutoModelForSequenceClassification.from_pretrained(self.bilgi["metin_modeli"], num_labels=k,
                                                                        ignore_mismatched_sizes=True)
        self.metin.load_state_dict(torch.load(os.path.join(klasor, "metin_modeli.pt"), map_location="cpu"))
        self.metin.to(self.cih).eval()
        self.clip = CLIPModel.from_pretrained(self.bilgi["gorsel_omurga"]).to(self.cih).eval()
        self.islemci = CLIPProcessor.from_pretrained(self.bilgi["gorsel_omurga"])
        b = torch.load(os.path.join(klasor, "gorsel_basligi.pt"), map_location="cpu")
        self.ort, self.sap = b["ort"], b["sap"]
        self.baslik = torch.nn.Linear(self.ort.shape[0], k)
        self.baslik.load_state_dict(b["durum"])
        self.baslik.eval()
        self.taban = np.asarray(self.bilgi["taban"])

    def metin_olas(self, metin):
        from src.egitim import metin_temizle
        with self.torch.no_grad():
            kod = self.tok([metin_temizle(metin)], truncation=True, max_length=64, return_tensors="pt").to(self.cih)
            return self.torch.softmax(self.metin(**kod).logits, 1)[0].cpu().numpy()

    def gorsel_olas(self, goruntu):
        with self.torch.no_grad():
            girdi = self.islemci(images=[goruntu], return_tensors="pt").to(self.cih)
            x = self.clip.visual_projection(self.clip.vision_model(**girdi).pooler_output).float().cpu()
            return self.torch.softmax(self.baslik((x - self.ort) / self.sap), 1)[0].numpy()


_canli = {}


def canli_hazir(v):
    return all(os.path.exists(os.path.join(KAYIT, v, f)) for f in ("bilgi.json", "metin_modeli.pt", "gorsel_basligi.pt"))


def canli_tahmin(v, metin, gorsel_b64):
    from PIL import Image
    with _kilit:
        if v not in _canli:
            _canli[v] = Canli(v)
    c = _canli[v]
    m = c.metin_olas(metin) if metin.strip() else None
    g = None
    if gorsel_b64:
        try:
            veri = base64.b64decode(gorsel_b64.split(",", 1)[-1], validate=True)
            goruntu = Image.open(io.BytesIO(veri))
            goruntu.verify()                                  # bozuk dosyayı modele vermeden yakala
            goruntu = Image.open(io.BytesIO(veri)).convert("RGB")
        except Exception:                                     # noqa: BLE001
            raise ValueError("Görüntü dosyası okunamadı (JPEG, PNG vb. bir görüntü seçin).") from None
        g = c.gorsel_olas(goruntu)
    if m is None and g is None:
        raise ValueError("Metin ya da görüntü girilmelidir.")
    return {"metin_olas": None if m is None else _yuvarla(m), "gorsel_olas": None if g is None else _yuvarla(g),
            **acikla(m, g, c.taban)}


EN_BUYUK_ISTEK = 10 * 1024 * 1024     # 10 MB: büyük görüntüler için yeterli, belleği korur
EN_UZUN_METIN = 5000                  # karakter; modeller zaten ilk 64-128 belirteci kullanır


class Isleyici(BaseHTTPRequestHandler):
    def _gonder(self, kod, govde, tur="application/json; charset=utf-8"):
        if isinstance(govde, (dict, list)):
            govde = json.dumps(govde, ensure_ascii=False).encode()
        self.send_response(kod)
        self.send_header("Content-Type", tur)
        self.send_header("Content-Length", str(len(govde)))
        self.end_headers()
        self.wfile.write(govde)

    def log_message(self, *a):
        pass

    def do_GET(self):
        u = urlparse(self.path)
        q = {a: b[0] for a, b in parse_qs(u.query).items()}
        try:
            if u.path == "/":
                return self._gonder(200, open(os.path.join(BURASI, "sayfa.html"), "rb").read(), "text/html; charset=utf-8")
            if u.path == "/api/bilgi":
                return self._gonder(200, {v: {"ad": d["ad"], "siniflar": d["siniflar"], "metin_adi": d["metin_adi"],
                                              "canli": canli_hazir(v)} for v, d in VERI.items()})
            if u.path == "/api/ornekler" and q.get("v") in VERI:
                return self._gonder(200, test_verisi(q["v"])["ornekler"])
            if u.path == "/gorsel" and q.get("v") in VERI:
                df = test_verisi(q["v"])["df"]
                i = int(q["i"]) if q.get("i", "").isdigit() else -1
                if not 0 <= i < len(df):
                    return self._gonder(404, {"hata": "yok"})
                yol = df.gorsel.iloc[i]          # yalnızca test kümesindeki dosyalar sunulur
                return self._gonder(200, open(yol, "rb").read(), mimetypes.guess_type(yol)[0] or "image/jpeg")
            self._gonder(404, {"hata": "bulunamadı"})
        except Exception:                         # noqa: BLE001  (iç ayrıntılar kullanıcıya gösterilmez)
            self._gonder(500, {"hata": "Sunucu hatası."})

    def do_POST(self):
        if urlparse(self.path).path != "/api/tahmin":
            return self._gonder(404, {"hata": "bulunamadı"})
        try:
            uzunluk = int(self.headers.get("Content-Length", 0))
            if not 0 < uzunluk <= EN_BUYUK_ISTEK:
                self.close_connection = True
                return self._gonder(413 if uzunluk > 0 else 400, {"hata": "İstek boş ya da çok büyük (en fazla 10 MB)."})
            try:
                istek = json.loads(self.rfile.read(uzunluk))
            except ValueError:
                return self._gonder(400, {"hata": "İstek okunamadı."})
            if not isinstance(istek, dict):
                return self._gonder(400, {"hata": "İstek biçimi hatalı."})
            metin, gorsel = istek.get("metin") or "", istek.get("gorsel")
            if not isinstance(metin, str) or (gorsel is not None and not isinstance(gorsel, str)):
                return self._gonder(400, {"hata": "Metin ve görüntü yazı olarak gönderilmelidir."})
            metin = metin[:EN_UZUN_METIN]
            v = istek.get("v")
            if v not in VERI:
                return self._gonder(400, {"hata": "veri seti bilinmiyor"})
            if not canli_hazir(v):
                return self._gonder(503, {"hata": "Canlı tahmin modelleri henüz hazır değil: "
                                                  "python -m arayuz.modelleri_hazirla çalıştırılmalı."})
            self._gonder(200, canli_tahmin(v, metin, gorsel))
        except ValueError as e:                   # canli_tahmin'in kullanıcıya yönelik mesajları
            self._gonder(400, {"hata": str(e)})
        except Exception:                         # noqa: BLE001
            self._gonder(500, {"hata": "Sunucu hatası."})


if __name__ == "__main__":
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8765
    print(f"Arayüz: http://127.0.0.1:{port}  (tarayıcıda açın; kapatmak için Ctrl+C)", flush=True)
    ThreadingHTTPServer(("127.0.0.1", port), Isleyici).serve_forever()
