"""fabricguard_v5 kopyasından iğne izi içermeyen fabricguard_v6 veri setini oluşturur.

Karar (2026-12-06): İğne izleri (özgün veri setindeki "Needle Mark Defect")
proje kapsamı dışında tutuldu. v5'te bu kutular delik/yırtık sınıfına
birleştirilmişti ve sınıfın büyük kısmını oluşturuyordu. Yalnızca etiketleri
silmek, iğne izlerini modele "kusursuz alan" gibi gösterirdi; bu yüzden iğne izi
etiketi taşıyan görseller tümüyle dışarıda bırakılır.

v5 ve özgün veri setleri değiştirilmez. Dışarıda bırakılan görseller
datasets/fabricguard_v6/excluded_images.csv dosyasına yazılır.
"""

from __future__ import annotations

import csv
import json
import shutil
from collections import Counter
from pathlib import Path

from build_dataset_v5 import LOCAL_DATASET, SPLITS, label_counts, original_name, source_of

PROJECT_DIR = Path(__file__).resolve().parent
SOURCE_DIR = PROJECT_DIR / "datasets" / "fabricguard_v5"
OUTPUT_DIR = PROJECT_DIR / "datasets" / "fabricguard_v6"


def needle_mark_class_ids() -> set[int]:
    text = (LOCAL_DATASET / "data.yaml").read_text(encoding="utf-8-sig")
    line = next(row for row in text.splitlines() if row.strip().startswith("names"))
    names = json.loads(line.split(":", 1)[1].strip().replace("'", '"'))
    ids = {index for index, name in enumerate(names) if "needle" in name.casefold()}
    if not ids:
        raise ValueError("Özgün veri setinde iğne izi sınıfı bulunamadı.")
    return ids


def has_needle_mark(split: str, name: str, needle_ids: set[int]) -> bool:
    label = LOCAL_DATASET / split / "labels" / f"{Path(original_name(name)).stem}.txt"
    if not label.is_file():
        raise FileNotFoundError(f"Özgün etiket bulunamadı: {label}")
    return any(
        row.strip() and int(float(row.split()[0])) in needle_ids
        for row in label.read_text(encoding="utf-8-sig").splitlines()
    )


def main() -> None:
    if not (SOURCE_DIR / "data.yaml").is_file():
        raise FileNotFoundError(f"Kaynak veri seti bulunamadı: {SOURCE_DIR}")
    staging = OUTPUT_DIR.with_name(f".{OUTPUT_DIR.name}.building")
    for folder in (OUTPUT_DIR, staging):
        if folder.exists():
            raise FileExistsError(f"Klasör zaten var, dokunulmadı: {folder}")

    needle_ids = needle_mark_class_ids()
    excluded, kept = [], {split: [] for split in SPLITS}
    for split in SPLITS:
        for path in sorted((SOURCE_DIR / "images" / split).iterdir()):
            name = path.name
            if source_of(name) == "local" and has_needle_mark(split, name, needle_ids):
                counts = label_counts(SOURCE_DIR / "labels" / split / f"{path.stem}.txt")
                excluded.append((split, name, "igne_izi", counts[0], counts[1]))
            else:
                kept[split].append(name)

    for split in SPLITS:
        (staging / "images" / split).mkdir(parents=True)
        (staging / "labels" / split).mkdir(parents=True)
        for name in kept[split]:
            label_name = f"{Path(name).stem}.txt"
            shutil.copy2(SOURCE_DIR / "images" / split / name, staging / "images" / split / name)
            shutil.copy2(SOURCE_DIR / "labels" / split / label_name, staging / "labels" / split / label_name)
    shutil.copytree(SOURCE_DIR / "source_metadata", staging / "source_metadata")

    with (staging / "excluded_images.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["bolum", "dosya", "neden", "delik_yirtik_kutu", "leke_kutu"])
        writer.writerows(excluded)

    (staging / "data.yaml").write_text(
        f"path: {json.dumps(OUTPUT_DIR.as_posix())}\n"
        "train: images/train\nval: images/valid\ntest: images/test\n"
        "nc: 2\nnames:\n  0: hole_or_tear\n  1: stain\n",
        encoding="utf-8",
    )
    shutil.move(str(staging), str(OUTPUT_DIR))

    print(f"Hazırlanan veri seti: {OUTPUT_DIR}")
    for split in SPLITS:
        boxes, background = Counter(), 0
        for name in kept[split]:
            counts = label_counts(OUTPUT_DIR / "labels" / split / f"{Path(name).stem}.txt")
            boxes.update(counts)
            background += not counts
        removed = sum(1 for row in excluded if row[0] == split)
        print(
            f"{split}: {len(kept[split])} görsel ({removed} iğne izli çıkarıldı), "
            f"delik/yırtık kutusu {boxes[0]}, leke kutusu {boxes[1]}, kusursuz görsel {background}"
        )


if __name__ == "__main__":
    main()
