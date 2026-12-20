"""Leke türü tahmini: YOLO/etiket kutusundaki lekenin rengine bakarak kahve, kan, mürekkep ya da sos (kimchi) der.

Piksel tabanlı adımlar (öğrenme yok, yalnızca en yakın komşu karşılaştırması):
  1. Leke maskesi: kutuda LAB renk farkı + Otsu eşikleme + morfoloji (leke kaldırmadaki yöntem).
  2. Renk imzası: Leke ışığın hangi rengini emiyor? Her kanal için optik yoğunluk
     OD = -log(leke / kumaş) hesaplanır. Bu, kumaşın renginden bağımsız bir "leke rengi"dir.
     Özellikler: OD yön vektörü (3), OD büyüklüğü, LAB'de lekenin kumaştan a/b farkı, HSV renk tonu.
  3. Sınıflandırma: Etiketli örneklerle en yakın komşu (k=3, özellikler ölçeklenmiş).

Ölçüm: Dosya adındaki tür (coffee, blood, ink, kimchi) doğru cevap kabul edilir. Aynı fotoğrafın
çoğaltılmış kopyaları (Roboflow .rf. sürümleri) aynı gruba konur; bir grup tahmin edilirken o grubun
hiçbir kopyası komşu olarak kullanılmaz (bir-grup-dışarıda çapraz doğrulama). Bu küçük bir ön denemedir.

    python leke_turu.py                    # deney: sonuclar/LEKE_TURU_SONUC.md
"""

from __future__ import annotations

import argparse
import re
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

PROJE = Path(__file__).resolve().parent
KAYNAK = PROJE.parent / "whitestar" / "datasets" / "fabricguard_v8"
TURLER = {"coffee": "kahve", "blood": "kan", "ink": "mürekkep", "kimchi": "sos (kimchi)"}
ONERI = {
    "kahve": "Soğuk suyla bastırarak alın, sonra sıvı deterjanla ovun; sıcak su lekeyi sabitleyebilir.",
    "kan": "Mutlaka soğuk suyla çalışın; sıcak su kanı kumaşa sabitler. Enzimli deterjan işe yarar.",
    "mürekkep": "Alttan kâğıt havlu koyup alkol ya da el dezenfektanıyla tamponlayın, ovmayın.",
    "sos (kimchi)": "Yağlı-renkli bir lekedir: önce bulaşık deterjanıyla yağı çözün, sonra soğuk suyla durulayın.",
}
UZANTI = {".jpg", ".jpeg", ".png"}


def oku(yol: Path):
    return cv2.imdecode(np.fromfile(str(yol), np.uint8), cv2.IMREAD_COLOR)


def tur_bul(ad: str):
    a = ad.lower()[4:] if ad.lower().startswith("dc__") else ad.lower()
    for k in TURLER:
        if a.startswith(k) or re.search(r"(^|[_\-])" + k + r"[\-_ ]?\d", a):
            return TURLER[k]
    return None


def grup(ad: str) -> str:
    return ad.split(".rf.")[0]


def maske_ve_kumas(kare, kutu):
    h, w = kare.shape[:2]
    x0, y0, x1, y1 = [int(round(v)) for v in kutu]
    x0, y0, x1, y1 = max(0, x0), max(0, y0), min(w, x1), min(h, y1)
    if x1 - x0 < 4 or y1 - y0 < 4:
        return None
    pay = max(6, int(0.25 * max(x1 - x0, y1 - y0)))
    ax, ay, bx, by = max(0, x0 - pay), max(0, y0 - pay), min(w, x1 + pay), min(h, y1 + pay)
    parca = cv2.GaussianBlur(kare[ay:by, ax:bx], (5, 5), 0)
    lab = cv2.cvtColor(parca, cv2.COLOR_BGR2LAB).astype(np.float32)
    ic = np.zeros(lab.shape[:2], bool)
    ic[y0 - ay:y1 - ay, x0 - ax:x1 - ax] = True
    if (~ic).sum() < 30:
        return None
    kumas_lab = np.median(lab[~ic], axis=0)
    fark = np.linalg.norm(lab - kumas_lab, axis=2)
    fark8 = np.clip(fark * 255 / max(float(np.percentile(fark[ic], 99)), 1.0), 0, 255).astype(np.uint8)
    esik, _ = cv2.threshold(fark8[ic], 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    m = ((fark8 > esik) & ic).astype(np.uint8)
    e = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    m = cv2.morphologyEx(cv2.morphologyEx(m, cv2.MORPH_OPEN, e), cv2.MORPH_CLOSE, e) > 0
    if m.sum() < 15:
        return None
    return parca, lab, m, ~ic


def ozellik(kare, kutu):
    """Bir lekenin renk imzası; leke bulunamazsa None."""
    s = maske_ve_kumas(kare, kutu)
    if s is None:
        return None
    parca, lab, m, kumas = s
    isik = np.maximum(parca.astype(np.float32) / 255.0, 1 / 255)
    od = -np.log(np.median(isik[m], axis=0) / np.median(isik[kumas], axis=0))  # B, G, R
    buyukluk = float(np.linalg.norm(od))
    yon = od / max(buyukluk, 1e-6)
    da, db = (np.median(lab[m], axis=0) - np.median(lab[kumas], axis=0))[1:] / 128.0
    hsv = cv2.cvtColor(parca, cv2.COLOR_BGR2HSV)[m]
    ton = np.deg2rad(np.median(hsv[:, 0].astype(np.float32)) * 2)
    doygunluk = float(np.median(hsv[:, 1])) / 255.0
    return np.array([*yon, min(buyukluk, 3.0) / 3.0, da, db, np.cos(ton) * doygunluk, np.sin(ton) * doygunluk],
                    np.float32)


def veri_topla(kaynak: Path, bolumler=("train", "valid", "test")):
    X, y, g, adlar = [], [], [], []
    for b in bolumler:
        klasor = kaynak / "images" / b
        if not klasor.is_dir():
            continue
        for yol in sorted(klasor.iterdir()):
            if yol.suffix.lower() not in UZANTI or not yol.name.startswith("dc__"):
                continue
            tur = tur_bul(yol.name)
            if tur is None:
                continue
            etiket = kaynak / "labels" / b / f"{yol.stem}.txt"
            kare = oku(yol)
            if kare is None or not etiket.is_file():
                continue
            h, w = kare.shape[:2]
            vektorler = []
            for satir in etiket.read_text(encoding="utf-8").splitlines():
                p = satir.split()
                if len(p) >= 5 and p[0] == "1":
                    cx, cy, bw, bh = map(float, p[1:5])
                    v = ozellik(kare, ((cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h))
                    if v is not None:
                        vektorler.append(v)
            if vektorler:  # fotoğraftaki lekelerin ortalama imzası
                X.append(np.mean(vektorler, axis=0))
                y.append(tur)
                g.append(grup(yol.name))
                adlar.append(yol.name)
    return np.array(X), np.array(y), np.array(g), adlar


def knn_tahmin(Xe, ye, x, k=3):
    uz = np.linalg.norm(Xe - x, axis=1)
    sira = np.argsort(uz)[:k]
    oy = Counter()
    for i in sira:
        oy[ye[i]] += 1.0 / (uz[i] + 1e-6)
    return oy.most_common(1)[0][0]


_REF = None


def _referans():
    global _REF
    if _REF is None:
        for yol in (PROJE / "models" / "leke_turu_ornekleri.npz", PROJE / "sonuclar" / "leke_turu_ornekleri.npz"):
            if yol.is_file():
                d = np.load(yol)
                _REF = ((d["X"] - d["ort"]) / d["sap"], d["y"].astype(str), d["ort"], d["sap"])
                break
        else:
            raise FileNotFoundError("leke_turu_ornekleri.npz bulunamadı")
    return _REF


def tahmin_et(kare, kutu, k=3):
    """Bir leke kutusu için (tür etiketi, {tür: oy payı}) döndürür; renk okunamazsa (None, {})."""
    v = ozellik(kare, kutu)
    if v is None:
        return None, {}
    Xn, y, ort, sap = _referans()
    x = (v - ort) / sap
    uz = np.linalg.norm(Xn - x, axis=1)
    oy = Counter()
    for i in np.argsort(uz)[:k]:
        oy[y[i]] += 1.0 / (uz[i] + 1e-6)
    toplam = sum(oy.values())
    pay = {t: o / toplam for t, o in oy.most_common()}
    sira = list(pay)
    # Kahve ve sos rengi çok benzer; ikisi de güçlü oy aldıysa ikisini birlikte söyle
    if len(sira) > 1 and set(sira[:2]) == {"kahve", "sos (kimchi)"} and pay[sira[1]] >= 0.3:
        return "kahve veya sos", {str(t): float(p) for t, p in pay.items()}
    return str(sira[0]), {str(t): float(p) for t, p in pay.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kaynak", type=Path, default=KAYNAK)
    ap.add_argument("--cikti", type=Path, default=PROJE / "sonuclar")
    s = ap.parse_args()
    X, y, g, adlar = veri_topla(s.kaynak)
    if len(X) < 8:
        raise SystemExit(f"Yeterli örnek yok ({len(X)}).")
    ort, sap = X.mean(0), X.std(0) + 1e-6
    Xn = (X - ort) / sap
    tahmin = np.empty(len(y), dtype=object)
    for grp in np.unique(g):
        test = g == grp
        tahmin[test] = [knn_tahmin(Xn[~test], y[~test], x) for x in Xn[test]]
    # Grup başına bir oy: aynı fotoğrafın kopyaları başarıyı şişirmesin
    grup_dogru = defaultdict(list)
    for gg, a, b in zip(g, y, tahmin):
        grup_dogru[gg].append(a == b)
    grup_basari = np.mean([np.mean(v) for v in grup_dogru.values()])
    turler = sorted(set(y))
    cogunluk = Counter(y).most_common(1)[0]
    md = [f"# Leke türü tahmini (ön deneme)", "",
          f"{len(y)} fotoğraf, {len(grup_dogru)} farklı kaynak fotoğraf grubu, {len(turler)} tür. "
          "Bir-grup-dışarıda çapraz doğrulama, k=3 en yakın komşu.", "",
          f"- Fotoğraf başına doğruluk: **%{100 * np.mean(tahmin == y):.1f}**".replace(".", ","),
          f"- Grup başına doğruluk: **%{100 * grup_basari:.1f}**".replace(".", ","),
          f"- Karşılaştırma (hep en sık türü söylemek: {cogunluk[0]}): %{100 * cogunluk[1] / len(y):.1f}".replace(".", ","),
          "", "| Gerçek \\ Tahmin | " + " | ".join(turler) + " | Doğru |", "|---|" + "---|" * (len(turler) + 1)]
    for t in turler:
        sat = [int(np.sum((y == t) & (tahmin == u))) for u in turler]
        md.append(f"| {t} | " + " | ".join(map(str, sat)) + f" | {sat[turler.index(t)]}/{int(np.sum(y == t))} |")
    md += ["", "Not: Doğru cevap dosya adından alındı; örnek sayısı küçük olduğu için sonuç yalnızca yön gösterir."]
    s.cikti.mkdir(parents=True, exist_ok=True)
    (s.cikti / "LEKE_TURU_SONUC.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    np.savez(s.cikti / "leke_turu_ornekleri.npz", X=X, y=y, ort=ort, sap=sap)
    print("\n".join(md))


if __name__ == "__main__":
    main()
