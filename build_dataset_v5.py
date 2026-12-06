"""fabricguard_v4 kopyasından temizlenmiş fabricguard_v5 veri setini oluşturur.

v4 ve özgün kaynak veri setleri değiştirilmez. Dışarıda bırakılan her görsel,
nedeniyle birlikte datasets/fabricguard_v5/excluded_images.csv dosyasına yazılır.

Dışarıda bırakma kuralları:
1. fabricspot_boyut_uyusmazligi: FabricSpotDefect görselinin dosyadaki piksel
   boyutu COCO etiketindeki genişlik/yükseklikle uyuşmuyor (ör. 4032x3024 ile
   3024x4032). Kutular COCO boyutuna göre ölçeklendiği için bu görsellerde leke
   kutuları büyük olasılıkla yanlış yerde duruyor. Doğru dönüş yönü görselden
   görsele değiştiği için kutular otomatik döndürülmez.
2. etiketsiz_eksik_iplik: Özgün veri setinde eksik iplik etiketi de taşıyan
   görseller. Eksik iplik sınıfı çıkarıldığı için bu bölgeler v4'te etiketsiz
   kalmış ve modele kusursuz alan gibi gösteriliyordu.
3. bolumler_arasi_tekrar: Aynı orijinal fotoğrafın (Roboflow kopyaları) birden
   fazla bölümde bulunması. Fotoğraf test > valid > train önceliğiyle yalnızca
   en öncelikli bölümde tutulur; diğer bölümlerdeki kopyaları çıkarılır.
"""

from __future__ import annotations

import csv
import json
import re
import shutil
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image


PROJECT_DIR = Path(__file__).resolve().parent
SOURCE_DIR = PROJECT_DIR / "datasets" / "fabricguard_v4"
OUTPUT_DIR = PROJECT_DIR / "datasets" / "fabricguard_v5"
LOCAL_DATASET = (
    PROJECT_DIR
    / "FabriDFabric Defect Detection Dataset"
    / "Febric Defect Detection and Segm.yolov11(annotation dataset)"
)
SPLITS = ("train", "valid", "test")
SPLIT_PRIORITY = {"test": 0, "valid": 1, "train": 2}
CLASS_NAMES = ["hole_or_tear", "stain"]


def source_of(name: str) -> str:
    return name.split("__", 1)[0]


def original_name(name: str) -> str:
    return name.split("__", 1)[1]


def roboflow_base(name: str) -> str:
    """Roboflow'un eklediği '_jpg.rf.<hash>' son ekini atarak orijinal adı verir."""
    stem = Path(original_name(name)).stem
    return re.split(r"_(?:jpg|jpeg|png|bmp|webp)\.rf\.", stem, flags=re.IGNORECASE)[0]


def missing_yarn_class_ids() -> set[int]:
    text = (LOCAL_DATASET / "data.yaml").read_text(encoding="utf-8-sig")
    match = re.search(r"^names\s*:\s*(\[.*\])\s*$", text, flags=re.MULTILINE)
    if not match:
        raise ValueError("Özgün veri setinin sınıf adları okunamadı.")
    names = json.loads(match.group(1).replace("'", '"'))
    ids = {index for index, name in enumerate(names) if "missing yarn" in name.casefold()}
    if not ids:
        raise ValueError("Özgün veri setinde eksik iplik sınıfı bulunamadı.")
    return ids


def fabricspot_mismatches() -> set[tuple[str, str]]:
    metadata = SOURCE_DIR / "source_metadata" / "FabricSpotDefect"
    result = set()
    for split in SPLITS:
        data = json.loads((metadata / f"{split}_annotations.coco.json").read_text(encoding="utf-8"))
        for info in data["images"]:
            name = f"fabricspot__{info['file_name']}"
            with Image.open(SOURCE_DIR / "images" / split / name) as image:
                if image.size != (int(info["width"]), int(info["height"])):
                    result.add((split, name))
    return result


def has_missing_yarn(split: str, name: str, yarn_ids: set[int]) -> bool:
    label = LOCAL_DATASET / split / "labels" / f"{Path(original_name(name)).stem}.txt"
    if not label.is_file():
        raise FileNotFoundError(f"Özgün etiket bulunamadı: {label}")
    for row in label.read_text(encoding="utf-8-sig").splitlines():
        if row.strip() and int(float(row.split()[0])) in yarn_ids:
            return True
    return False


def label_counts(label_path: Path) -> Counter:
    counts = Counter()
    for row in label_path.read_text(encoding="utf-8").splitlines():
        if row.strip():
            counts[int(row.split()[0])] += 1
    return counts


def main() -> None:
    if not (SOURCE_DIR / "data.yaml").is_file():
        raise FileNotFoundError(f"Kaynak veri seti bulunamadı: {SOURCE_DIR}")
    staging = OUTPUT_DIR.with_name(f".{OUTPUT_DIR.name}.building")
    for folder in (OUTPUT_DIR, staging):
        if folder.exists():
            raise FileExistsError(f"Klasör zaten var, dokunulmadı: {folder}")

    yarn_ids = missing_yarn_class_ids()
    spot_mismatch = fabricspot_mismatches()

    images = {
        split: sorted(p.name for p in (SOURCE_DIR / "images" / split).iterdir() if p.is_file())
        for split in SPLITS
    }

    # Aynı orijinal fotoğrafın bulunduğu bölümler (kaynak bazında).
    splits_of_base: dict[tuple[str, str], set[str]] = defaultdict(set)
    for split in SPLITS:
        for name in images[split]:
            if source_of(name) in ("local", "wnw"):
                splits_of_base[(source_of(name), roboflow_base(name))].add(split)

    excluded: list[tuple[str, str, str, int, int]] = []
    kept: dict[str, list[str]] = {split: [] for split in SPLITS}
    for split in SPLITS:
        for name in images[split]:
            source = source_of(name)
            reason = None
            if source == "fabricspot" and (split, name) in spot_mismatch:
                reason = "fabricspot_boyut_uyusmazligi"
            elif source == "local" and has_missing_yarn(split, name, yarn_ids):
                reason = "etiketsiz_eksik_iplik"
            elif source in ("local", "wnw"):
                home = min(splits_of_base[(source, roboflow_base(name))], key=SPLIT_PRIORITY.get)
                if home != split:
                    reason = f"bolumler_arasi_tekrar({home}_bolumunde_tutuldu)"
            if reason:
                counts = label_counts(SOURCE_DIR / "labels" / split / f"{Path(name).stem}.txt")
                excluded.append((split, name, reason, counts[0], counts[1]))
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
        "train: images/train\n"
        "val: images/valid\n"
        "test: images/test\n"
        "nc: 2\n"
        "names:\n"
        "  0: hole_or_tear\n"
        "  1: stain\n",
        encoding="utf-8",
    )

    shutil.move(str(staging), str(OUTPUT_DIR))

    print(f"Hazırlanan veri seti: {OUTPUT_DIR}")
    reasons = Counter((split, reason.split("(")[0]) for split, _, reason, _, _ in excluded)
    for (split, reason), count in sorted(reasons.items()):
        print(f"Çıkarılan [{split}] {reason}: {count} görsel")
    for split in SPLITS:
        boxes = Counter()
        background = 0
        for name in kept[split]:
            counts = label_counts(OUTPUT_DIR / "labels" / split / f"{Path(name).stem}.txt")
            boxes.update(counts)
            background += not counts
        print(
            f"{split}: {len(kept[split])} görsel (önce {len(images[split])}), "
            f"delik/yırtık kutusu {boxes[0]}, leke kutusu {boxes[1]}, kusursuz görsel {background}"
        )


if __name__ == "__main__":
    main()
