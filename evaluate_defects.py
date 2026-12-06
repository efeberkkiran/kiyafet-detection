"""Bir YOLO kusur modelini seçilen veri seti bölümünde ölçer ve sonucu CSV'ye ekler.

Örnek:
    python evaluate_defects.py --weights models/defect_detector_yolo26n.pt --data datasets/fabricguard_v5/data.yaml --split valid --label mevcut_model

Ayar ve veri kararları için --split valid kullanın; test bölümü yalnızca nihai
karşılaştırma içindir.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from datetime import datetime
from pathlib import Path

import torch
from ultralytics import YOLO


PROJECT_DIR = Path(__file__).resolve().parent
RESULTS_CSV = PROJECT_DIR / "models" / "evaluations.csv"
RUNS_DIR = PROJECT_DIR / "models" / "runs" / "detect"
FIELDS = [
    "zaman", "etiket", "agirlik", "agirlik_sha256_ilk12", "veri", "bolum",
    "gorsel", "nesne", "sinif", "precision", "recall", "mAP50", "mAP50_95",
]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--split", choices=("valid", "val", "test"), default="valid")
    parser.add_argument("--label", required=True, help="Bu ölçüm için kısa ad")
    parser.add_argument("--imgsz", type=int, default=640)
    args = parser.parse_args()

    split = "val" if args.split == "valid" else args.split
    weights = args.weights.resolve()
    digest = hashlib.sha256(weights.read_bytes()).hexdigest()[:12]
    device = 0 if torch.cuda.is_available() else "cpu"

    model = YOLO(str(weights))
    metrics = model.val(
        data=str(args.data.resolve()),
        split=split,
        imgsz=args.imgsz,
        batch=16,
        device=device,
        workers=0,
        project=str(RUNS_DIR),
        name=f"eval_{args.label}_{args.split}",
        plots=True,
    )

    box = metrics.box
    stats = metrics.nt_per_class if hasattr(metrics, "nt_per_class") else None
    # Ölçülen bölümdeki görsel sayısı (metrics nesnesi bunu vermiyor).
    config = dict(
        line.split(":", 1) for line in args.data.read_text(encoding="utf-8").splitlines()
        if ":" in line and not line.startswith(" ")
    )
    image_dir = Path(json.loads(config["path"].strip())) / config["val" if split == "val" else "test"].strip()
    image_count = sum(1 for f in image_dir.iterdir() if f.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"})
    rows = [{
        "sinif": "tumu",
        "precision": box.mp, "recall": box.mr, "mAP50": box.map50, "mAP50_95": box.map,
        "nesne": int(stats.sum()) if stats is not None else "",
    }]
    for index, class_id in enumerate(box.ap_class_index):
        p, r, ap50, ap = box.class_result(index)
        rows.append({
            "sinif": model.names[int(class_id)],
            "precision": p, "recall": r, "mAP50": ap50, "mAP50_95": ap,
            "nesne": int(stats[int(class_id)]) if stats is not None else "",
        })

    common = {
        "zaman": datetime.now().isoformat(timespec="seconds"),
        "etiket": args.label,
        "agirlik": weights.relative_to(PROJECT_DIR).as_posix() if weights.is_relative_to(PROJECT_DIR) else str(weights),
        "agirlik_sha256_ilk12": digest,
        "veri": args.data.as_posix(),
        "bolum": args.split,
        "gorsel": image_count,
    }
    new_file = not RESULTS_CSV.exists()
    with RESULTS_CSV.open("a", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=FIELDS)
        if new_file:
            writer.writeheader()
        for row in rows:
            out = {**common, **row}
            for key in ("precision", "recall", "mAP50", "mAP50_95"):
                out[key] = f"{float(out[key]):.4f}"
            writer.writerow(out)
            print(
                f"{out['sinif']:>14}: nesne={out['nesne']} P={float(out['precision']):.1%} "
                f"R={float(out['recall']):.1%} mAP50={float(out['mAP50']):.1%} "
                f"mAP50-95={float(out['mAP50_95']):.1%}"
            )
    print(f"Sonuç eklendi: {RESULTS_CSV}")


if __name__ == "__main__":
    main()
