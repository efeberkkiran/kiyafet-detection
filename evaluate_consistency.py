"""Kusur modelini kullanıcının gözünden ölçer: fotoğraf düzeyinde başarı ve tutarlılık.

mAP kutuların tam yerini ölçer; kullanıcı ise "kusurlu kıyafette uyarı veriyor mu?"
ve "aynı fotoğrafı biraz farklı çekince sonuç değişiyor mu?" diye sorar.

Ölçülenler (sınıf başına ve "herhangi bir kusur" için):
- Yakalama: Etiketinde o sınıf bulunan fotoğrafların yüzde kaçında model o sınıftan
  en az bir kutu verdi.
- Yanlış alarm: Etiketinde o sınıf bulunmayan fotoğrafların yüzde kaçında model o
  sınıftan kutu verdi.
- Tutarlılık: Fotoğraf yatay çevrilince, %15 aydınlatılınca ve %80 ölçeğe
  küçültülünce "bu sınıf var/yok" kararı yüzde kaç fotoğrafta hiç değişmedi.

Örnek:
    python evaluate_consistency.py --weights models/defect_detector_yolo26n.pt --data datasets/fabricguard_v8/data.yaml --split valid --label mevcut_model --conf 0.25 --stain-conf 0.15 0.25

Ayar kararları için --split valid kullanın; test bölümü yalnızca nihai ölçüm içindir.
"""

from __future__ import annotations

import argparse
import csv
import json
from datetime import datetime
from pathlib import Path

import torch
from PIL import Image, ImageEnhance, ImageOps
from ultralytics import YOLO

from fabricguard_inference import predict

PROJECT_DIR = Path(__file__).resolve().parent
RESULTS_CSV = PROJECT_DIR / "models" / "consistency.csv"
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
CLASS_NAMES = {0: "Delik / yırtık", 1: "Leke"}
FIELDS = ["zaman", "etiket", "agirlik", "veri", "bolum", "esik", "leke_esigi", "parca", "imgsz",
          "sinif", "yakalama", "yanlis_alarm", "tutarlilik", "kusurlu_gorsel", "kusursuz_gorsel"]
VARIANTS = {
    "cevirme": ImageOps.mirror,
    "parlaklik": lambda im: ImageEnhance.Brightness(im).enhance(1.15),
    "olcek": lambda im: im.resize((max(1, int(im.width * 0.8)), max(1, int(im.height * 0.8)))),
}


def image_dir(data_yaml: Path, split: str) -> Path:
    config = dict(
        line.split(":", 1) for line in data_yaml.read_text(encoding="utf-8").splitlines()
        if ":" in line and not line.startswith(" ")
    )
    key = "val" if split == "valid" else "test"
    return Path(json.loads(config["path"].strip())) / config[key].strip()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--split", choices=("valid", "test"), default="valid")
    parser.add_argument("--label", required=True)
    parser.add_argument("--conf", type=float, nargs="+", default=[0.25],
                        help="Delik / yırtık eşiği (birden çok değer denenebilir)")
    parser.add_argument("--stain-conf", type=float, nargs="+", default=None,
                        help="Leke eşiği; verilmezse --conf ile aynı")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--grid", type=int, default=1, help="Parçalı tarama: 1 (kapalı), 2 veya 3")
    parser.add_argument("--no-variants", action="store_true", help="Tutarlılık testini atla (hızlı)")
    args = parser.parse_args()

    folder = image_dir(args.data, args.split)
    # Eğitimin disk önbelleği (.npy) aynı klasörde durabilir; yalnız görseller alınır.
    paths = sorted(p for p in folder.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES)
    truth = []
    for path in paths:
        label = folder.parent.parent / "labels" / folder.name / f"{path.stem}.txt"
        rows = label.read_text(encoding="utf-8").splitlines() if label.is_file() else []
        truth.append({int(r.split()[0]) for r in rows if r.strip()})

    device = 0 if torch.cuda.is_available() else "cpu"
    model = YOLO(str(args.weights))

    # Tüm eşikler için tek geçiş: en düşük eşikle tahmin al, skorları sakla.
    low = min(args.conf + (args.stain_conf or []))
    variants = {} if args.no_variants else VARIANTS
    scores = []  # her görsel için {görünüm: {sınıf: en yüksek skor}}
    for path in paths:
        with Image.open(path) as raw:
            image = ImageOps.exif_transpose(raw).convert("RGB")
        views = {"orijinal": image, **{name: fn(image) for name, fn in variants.items()}}
        per_view = {}
        for name, view in views.items():
            boxes = predict(model, view, low, args.imgsz, device, grid=args.grid).boxes
            best = {}
            for c, s in zip(boxes.cls.tolist(), boxes.conf.tolist()):
                best[int(c)] = max(best.get(int(c), 0.0), s)
            per_view[name] = best
        scores.append(per_view)

    rows_out = []
    for conf in args.conf:
        for stain_conf in (args.stain_conf or [conf]):
            limit = {0: conf, 1: stain_conf}

            def has(view_scores, class_id):
                return view_scores.get(class_id, 0.0) >= limit[class_id]

            print(f"\nDelik/yırtık eşiği {conf:.2f}, leke eşiği {stain_conf:.2f}, parça {args.grid} "
                  f"({len(paths)} görsel, {args.split}):")
            checks = list(CLASS_NAMES.items()) + [(None, "Herhangi kusur")]
            for class_id, name in checks:
                ids = [class_id] if class_id is not None else list(CLASS_NAMES)

                def flag(view_scores):
                    return any(has(view_scores, c) for c in ids)

                positives = [i for i, t in enumerate(truth) if t & set(ids)]
                negatives = [i for i, t in enumerate(truth) if not t & set(ids)]
                hit = sum(flag(scores[i]["orijinal"]) for i in positives) / max(1, len(positives))
                false_alarm = sum(flag(scores[i]["orijinal"]) for i in negatives) / max(1, len(negatives))
                stable = (sum(
                    all(flag(v) == flag(s["orijinal"]) for v in s.values()) for s in scores
                ) / len(scores)) if variants else float("nan")
                print(f"  {name:>15}: yakalama %{hit*100:.1f} · yanlış alarm %{false_alarm*100:.1f} · "
                      f"tutarlılık %{stable*100:.1f} ({len(positives)} kusurlu / {len(negatives)} değil)")
                rows_out.append({
                    "esik": conf, "leke_esigi": stain_conf, "parca": args.grid, "sinif": name,
                    "yakalama": f"{hit:.4f}", "yanlis_alarm": f"{false_alarm:.4f}",
                    "tutarlilik": f"{stable:.4f}", "kusurlu_gorsel": len(positives),
                    "kusursuz_gorsel": len(negatives),
                })

    common = {
        "zaman": datetime.now().isoformat(timespec="seconds"), "etiket": args.label,
        "agirlik": args.weights.as_posix(), "veri": args.data.as_posix(), "bolum": args.split,
        "imgsz": args.imgsz,
    }
    new_file = not RESULTS_CSV.exists()
    with RESULTS_CSV.open("a", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=FIELDS)
        if new_file:
            writer.writeheader()
        for row in rows_out:
            writer.writerow({**common, **row})
    print(f"\nSonuç eklendi: {RESULTS_CSV}")


if __name__ == "__main__":
    main()
