"""Arayüz için performans ve güvenlik testleri. Önce sunucuyu başlatın: python -m arayuz.sunucu
Kullanım: python -m arayuz.testler_performans_guvenlik
"""
import socket, base64, json, time, statistics, urllib.request, urllib.error, http.client, os, subprocess, concurrent.futures as cf
U = "http://127.0.0.1:8765"; H = ("127.0.0.1", 8765)
def get(p):
    try:
        with urllib.request.urlopen(U + p, timeout=60) as r: return r.status, r.read()
    except urllib.error.HTTPError as e: return e.code, e.read()
def post(d, ham=None, tur="application/json"):
    q = urllib.request.Request(U + "/api/tahmin", data=ham if ham is not None else json.dumps(d).encode(), headers={"Content-Type": tur})
    t = time.time()
    try:
        with urllib.request.urlopen(q, timeout=120) as r: return r.status, r.read(), time.time() - t
    except urllib.error.HTTPError as e: return e.code, e.read(), time.time() - t
def rss():
    pid = subprocess.run(["lsof", "-t", "-iTCP:8765", "-sTCP:LISTEN"], capture_output=True, text=True).stdout.split()[0]
    return int(subprocess.run(["ps", "-o", "rss=", "-p", pid], capture_output=True, text=True).stdout) / 1024
_, img = get("/gorsel?v=crisismmd&i=79"); durl = "data:image/jpeg;base64," + base64.b64encode(img).decode()
metin = "Bridge collapsed after the earthquake, roads are closed"
print("bellek başlangıç (MB): %.0f" % rss())
print("=== PERFORMANS (ısınmış sunucu)")
for ad, d in [("yalnız metin", {"v": "crisismmd", "metin": metin}), ("yalnız görüntü", {"v": "crisismmd", "gorsel": durl}),
              ("metin+görüntü", {"v": "crisismmd", "metin": metin, "gorsel": durl}), ("MVSA metin+görüntü", {"v": "mvsa", "metin": "What a day", "gorsel": durl})]:
    post(d); post(d)
    ts = [post(d)[2] * 1000 for _ in range(30)]
    ts.sort(); print(f"{ad}: ortanca {statistics.median(ts):.1f} ms, %95 {ts[int(0.95*len(ts))-1]:.1f} ms, en çok {ts[-1]:.1f} ms (n=30)")
for ad, p in [("test örnekleri listesi (CrisisMMD)", "/api/ornekler?v=crisismmd"), ("görüntü dosyası", "/gorsel?v=crisismmd&i=79")]:
    ts = []
    for _ in range(30):
        t = time.time(); get(p); ts.append((time.time() - t) * 1000)
    ts.sort(); print(f"{ad}: ortanca {statistics.median(ts):.1f} ms, en çok {ts[-1]:.1f} ms (n=30)")
d = {"v": "crisismmd", "metin": metin, "gorsel": durl}
for es in (1, 4, 8):
    t = time.time()
    with cf.ThreadPoolExecutor(es) as ex: kod = list(ex.map(lambda _: post(d)[0], range(40)))
    s = time.time() - t; print(f"eş zamanlı {es} kullanıcı: 40 istek {s:.1f} sn, {40/s:.1f} istek/sn, hepsi 200: {all(k==200 for k in kod)}")
print("bellek yük sonrası (MB): %.0f" % rss())
print("=== GÜVENLİK")
def g(ad, sonuc): print(f"{ad}: {sonuc}")
for p in ["/gorsel?v=crisismmd&i=-1", "/gorsel?v=crisismmd&i=99999", "/gorsel?v=crisismmd&i=abc", "/gorsel?v=../../etc&i=0",
          "/../../../../etc/passwd", "/%2e%2e/%2e%2e/etc/passwd", "/arayuz/sunucu.py", "/sunucu.py", "/api/ornekler?v=yok"]:
    k, b = get(p); g("GET " + p, f"{k} {b[:70]!r}")
g("Bozuk JSON", post(None, ham=b"{bozuk")[:2])
g("JSON dizi", post(None, ham=b"[1,2]")[:2])
g("Bilinmeyen veri seti", post({"v": "x", "metin": "a"})[:2])
g("Görüntü olmayan base64", post({"v": "crisismmd", "gorsel": base64.b64encode(b"merhaba").decode()})[:2])
g("Geçersiz base64", post({"v": "crisismmd", "gorsel": "%%%"})[:2])
g("Metin sayı", post({"v": "crisismmd", "metin": 123})[:2])
g("HTML/betik içeren metin", post({"v": "crisismmd", "metin": "<script>alert(1)</script> flood"})[:2])
k, b, t = post({"v": "crisismmd", "metin": "flood " * 200000}); g("Çok uzun metin (1,2 MB)", f"{k} {t:.2f} sn")
c = http.client.HTTPConnection(*H, timeout=30); c.putrequest("POST", "/api/tahmin"); c.putheader("Content-Length", "-5"); c.endheaders()
try: r = c.getresponse(); g("Negatif Content-Length", f"{r.status} {r.read()[:60]!r}")
except Exception as e: g("Negatif Content-Length", f"bağlantı hatası {type(e).__name__}")
s = socket.create_connection(H); s.sendall(b"POST /api/tahmin HTTP/1.1\r\nHost: x\r\nContent-Length: 20971520\r\n\r\n")
g("20 MB istek", s.recv(200).split(b"\r\n")[0].decode()); s.close()
print("bellek son (MB): %.0f" % rss())
k, _ = get("/"); g("Sunucu hâlâ çalışıyor", k)
import socket
ip = subprocess.run(["ipconfig", "getifaddr", "en0"], capture_output=True, text=True).stdout.strip() or "192.168.1.1"
try:
    socket.create_connection((ip, 8765), timeout=3); g(f"Ağdan erişim ({ip})", "AÇIK")
except Exception as e: g(f"Ağdan erişim ({ip})", f"kapalı ({type(e).__name__})")
