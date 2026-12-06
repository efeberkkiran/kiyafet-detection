"""fabricguard_v6, Roboflow "fabric defects model" ve "Defect-Clothes" verisinden fabricguard_v8 oluşturur.

v7 ile aynı kurallar; ek olarak gerçek kıyafet fotoğraflarından oluşan Defect-Clothes
v3 (CC BY 4.0, https://universe.roboflow.com/hawadz/defect-clothes-ukrks) eklenir:
hole ve cut -> hole_or_tear, stain -> stain; kıyafetin tamamını çeviren "clothes"
kutusu atılır (yalnız onu taşıyan fotoğraf kusursuz örnek olur).


Amaç: tahminlerin tutarlı olması ve ölçümlerin gerçek başarıyı göstermesi.

1. Yeni veri: Roboflow Universe "fabric defects model" v5 (CC BY 4.0,
   https://universe.roboflow.com/fabricdefects-okk0f/fabric-defects-model).
   Gerçek kumaş/kıyafet fotoğraflarında delik, yırtık ve leke içerir.
   - hole  -> hole_or_tear (0), stain -> stain (1)
   - "defect free" kutusu bütün görseli çevirir; kutu atılır, görsel kusursuz örnek olur.
   - "vertical" (anlamı belirsiz çizgi kusuru) içeren görseller tümüyle çıkarılır;
     yalnız etiketi silmek bu bölgeleri kusursuz gibi gösterirdi.
   - Çokgen etiketler kapsayan kutuya çevrilir.
2. Gruplu bölme: Aynı fotoğrafın parçaları veya art arda çekilmiş neredeyse aynı
   kareler farklı bölümlere düşerse model ezberlediğini "başarı" gibi gösterir.
   Bu yüzden görseller gruplanır ve her grup tek bölümde tutulur:
   - WNW yırtık görselleri: aynı kaynak fotoğraftan (IMG...) kesilen parçalar bir grup.
   - Roboflow kopyaları: aynı temel ad bir grup.
   - Görsel benzerliği: 48x48 gri tonda korelasyonu >= 0,97 olan görseller bir grup.
   v6'nın yerel/FabricSpot görsellerini içeren gruplar test > valid > train
   önceliğiyle mevcut bölümlerinden birinde tutulur. Yalnız WNW ve yeni veriden
   oluşan gruplar, grup adının özetine göre %70/%15/%15 oranında yeniden dağıtılır.

v6 ve kaynak veriler değiştirilmez. Çıkarılan görseller excluded_images.csv'ye,
grup bilgisi groups.csv'ye yazılır.
"""

from __future__ import annotations

import csv
import hashlib
import json
import re
import shutil
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

PROJECT_DIR = Path(__file__).resolve().parent
V6_DIR = PROJECT_DIR / "datasets" / "fabricguard_v6"
OUTPUT_DIR = PROJECT_DIR / "datasets" / "fabricguard_v8"
SPLITS = ("train", "valid", "test")
SPLIT_PRIORITY = {"test": 0, "valid": 1, "train": 2}
SIMILARITY = 0.97

# (ön ek, klasör, sınıf eşlemesi, atılacak kutular, görseli dışarıda bırakan sınıflar)
EXTRA_SOURCES = [
    ("fdm", PROJECT_DIR / "datasets" / "sources" / "fabric_defects_model_v5",
     {"hole": 0, "stain": 1}, {"defect free"}, {"vertical"}),
    ("dc", PROJECT_DIR / "datasets" / "sources" / "defect_clothes_v3",
     {"hole": 0, "cut": 0, "stain": 1}, {"clothes"}, set()),
]


def roboflow_base(stem: str) -> str:
    return re.split(r"_(?:jpg|jpeg|png|bmp|webp)\.rf\.", stem, flags=re.IGNORECASE)[0]


def wnw_photo(stem: str) -> str:
    """'wnw__IMG20260512200731-jpg_wnw_t25_jpg.rf...' -> 'IMG20260512200731'."""
    return re.split(r"-jpg|_jpg|\.jpg", stem.split("__", 1)[1], flags=re.IGNORECASE)[0]


def class_names(data_yaml: Path) -> list[str]:
    line = next(r for r in data_yaml.read_text(encoding="utf-8").splitlines() if r.startswith("names"))
    return json.loads(line.split(":", 1)[1].strip().replace("'", '"'))


def to_box(values: list[str]) -> tuple[float, float, float, float]:
    numbers = list(map(float, values))
    if len(numbers) == 4:
        return tuple(numbers)
    xs, ys = numbers[0::2], numbers[1::2]
    x0, x1 = max(0.0, min(xs)), min(1.0, max(xs))
    y0, y1 = max(0.0, min(ys)), min(1.0, max(ys))
    return ((x0 + x1) / 2, (y0 + y1) / 2, x1 - x0, y1 - y0)


def image_vector(path: Path) -> np.ndarray:
    with Image.open(path) as image:
        a = np.asarray(image.convert("L").resize((48, 48)), dtype=np.float32).flatten()
    a -= a.mean()
    norm = np.linalg.norm(a)
    return a / norm if norm else a


class Groups:
    def __init__(self, size: int):
        self.parent = list(range(size))

    def find(self, i: int) -> int:
        while self.parent[i] != i:
            self.parent[i] = self.parent[self.parent[i]]
            i = self.parent[i]
        return i

    def join(self, i: int, j: int) -> None:
        self.parent[self.find(i)] = self.find(j)


def main() -> None:
    staging = OUTPUT_DIR.with_name(f".{OUTPUT_DIR.name}.building")
    for folder in (OUTPUT_DIR, staging):
        if folder.exists():
            raise FileExistsError(f"Klasör zaten var, dokunulmadı: {folder}")
    for required in [V6_DIR / "data.yaml"] + [d / "data.yaml" for _, d, *_ in EXTRA_SOURCES]:
        if not required.is_file():
            raise FileNotFoundError(f"Gerekli dosya bulunamadı: {required}")

    # Her öğe: (yeni ad, kaynak görsel, eski bölüm, kaynak türü, YOLO satırları)
    items: list[dict] = []
    excluded: list[tuple[str, str, str]] = []

    for split in SPLITS:
        for image in sorted((V6_DIR / "images" / split).iterdir()):
            label = V6_DIR / "labels" / split / f"{image.stem}.txt"
            items.append({
                "name": image.name, "image": image, "split": split,
                "source": image.name.split("__", 1)[0],
                "rows": label.read_text(encoding="utf-8").splitlines(),
            })

    for prefix, folder, class_map, drop_box, exclude_image in EXTRA_SOURCES:
        names = class_names(folder / "data.yaml")
        for split in SPLITS:
            for image in sorted((folder / split / "images").iterdir()):
                raw = (folder / split / "labels" / f"{image.stem}.txt").read_text(encoding="utf-8")
                rows, skip = [], None
                for row in raw.splitlines():
                    values = row.split()
                    if not values:
                        continue
                    name = names[int(values[0])]
                    if name in exclude_image:
                        skip = f"belirsiz_sinif_{name}"
                        break
                    if name in drop_box:
                        continue
                    x, y, w, h = to_box(values[1:])
                    if w > 0 and h > 0:
                        rows.append(f"{class_map[name]} {x:.6f} {y:.6f} {w:.6f} {h:.6f}")
                new_name = f"{prefix}__{image.name}"
                if skip:
                    excluded.append((split, new_name, skip))
                    continue
                items.append({"name": new_name, "image": image, "split": split, "source": prefix, "rows": rows})

    # Gruplama
    groups = Groups(len(items))
    by_key: dict[str, int] = {}
    for index, item in enumerate(items):
        stem = Path(item["name"]).stem
        keys = [f"{item['source']}|{roboflow_base(stem.split('__', 1)[1])}"]
        if item["source"] == "wnw":
            keys.append(f"wnw_photo|{wnw_photo(stem)}")
        for key in keys:
            if key in by_key:
                groups.join(index, by_key[key])
            else:
                by_key[key] = index

    vectors = np.stack([image_vector(item["image"]) for item in items])
    for start in range(0, len(items), 500):
        block = vectors[start:start + 500] @ vectors.T
        for i, j in zip(*np.where(block >= SIMILARITY)):
            if start + i != j:
                groups.join(start + i, j)

    members: dict[int, list[int]] = defaultdict(list)
    for index in range(len(items)):
        members[groups.find(index)].append(index)

    final_split: dict[int, str] = {}
    group_rows = []
    for root, indices in members.items():
        sources = {items[i]["source"] for i in indices}
        old_splits = {items[i]["split"] for i in indices}
        group_name = min(items[i]["name"] for i in indices)
        if sources & {"local", "fabricspot"}:
            target = min((items[i]["split"] for i in indices if items[i]["source"] in ("local", "fabricspot")),
                         key=SPLIT_PRIORITY.get)
        elif len(old_splits) == 1 and len(indices) == 1 and sources <= {"fdm", "dc"}:
            target = next(iter(old_splits))
        else:
            bucket = int(hashlib.sha256(group_name.encode()).hexdigest(), 16) % 100
            target = "train" if bucket < 70 else "valid" if bucket < 85 else "test"
        for i in indices:
            final_split[i] = target
        group_rows.append((group_name, len(indices), "+".join(sorted(sources)), "+".join(sorted(old_splits)), target))

    for split in SPLITS:
        (staging / "images" / split).mkdir(parents=True)
        (staging / "labels" / split).mkdir(parents=True)
    for index, item in enumerate(items):
        split = final_split[index]
        target = staging / "images" / split / item["name"]
        shutil.copy2(item["image"], target)
        (staging / "labels" / split / f"{Path(item['name']).stem}.txt").write_text(
            "\n".join(item["rows"]) + ("\n" if item["rows"] else ""), encoding="utf-8"
        )

    shutil.copytree(V6_DIR / "source_metadata", staging / "source_metadata")
    for prefix, folder, *_ in EXTRA_SOURCES:
        meta = staging / "source_metadata" / folder.name
        meta.mkdir(parents=True)
        for name in ("data.yaml", "README.roboflow.txt", "README.dataset.txt"):
            if (folder / name).is_file():
                shutil.copy2(folder / name, meta / name)

    with (staging / "excluded_images.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["bolum", "dosya", "neden"])
        writer.writerows(excluded)
    with (staging / "groups.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["grup", "gorsel_sayisi", "kaynaklar", "eski_bolumler", "yeni_bolum"])
        writer.writerows(sorted(group_rows))

    (staging / "data.yaml").write_text(
        f"path: {json.dumps(OUTPUT_DIR.as_posix())}\n"
        "train: images/train\nval: images/valid\ntest: images/test\n"
        "nc: 2\nnames:\n  0: hole_or_tear\n  1: stain\n",
        encoding="utf-8",
    )
    shutil.move(str(staging), str(OUTPUT_DIR))

    print(f"Hazırlanan veri seti: {OUTPUT_DIR}")
    print(f"Çıkarılan yeni veri görseli (belirsiz sınıf): {len(excluded)}")
    moved = sum(1 for i, item in enumerate(items) if final_split[i] != item["split"])
    print(f"Grup kuralı nedeniyle bölümü değişen görsel: {moved}")
    for split in SPLITS:
        boxes, background, sources = Counter(), 0, Counter()
        for i, item in enumerate(items):
            if final_split[i] != split:
                continue
            sources[item["source"]] += 1
            counts = Counter(int(r.split()[0]) for r in item["rows"] if r.strip())
            boxes.update(counts)
            background += not counts
        print(
            f"{split}: {sum(sources.values())} görsel {dict(sources)}, delik/yırtık kutusu {boxes[0]}, "
            f"leke kutusu {boxes[1]}, kusursuz görsel {background}"
        )


if __name__ == "__main__":
    main()
