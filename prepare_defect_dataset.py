from __future__ import annotations

import argparse
import ast
import hashlib
import json
import re
import shutil
import tempfile
import zipfile
from collections import Counter
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen



PROJECT_DIR = Path(__file__).resolve().parent
LOCAL_DATASET = (
    PROJECT_DIR
    / "FabriDFabric Defect Detection Dataset"
    / "Febric Defect Detection and Segm.yolov11(annotation dataset)"
)
DEFAULT_OUTPUT = PROJECT_DIR / "datasets" / "fabricguard_v4"
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
CLASS_NAMES = ["hole_or_tear", "stain"]
FABRICSPOT_DATASET_ID = "6574nhzm8x"
FABRICSPOT_SPLIT_FOLDERS = {
    "train": "951c1803-6fca-4797-b17a-a41d8bcbaf59",
    "valid": "0f18c7ae-1915-4618-b653-a9e3b66afb05",
    "test": "6fe82d71-2d01-44a8-9118-ea6a256e26df",
}


def normalized_name(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", value.casefold()).strip()


def read_names(data_yaml: Path) -> dict[int, str]:
    lines = data_yaml.read_text(encoding="utf-8-sig").splitlines()
    for line_index, line in enumerate(lines):
        match = re.match(r"^\s*names\s*:\s*(.*)$", line)
        if not match:
            continue

        inline_names = match.group(1).strip()
        if inline_names:
            raw_names = ast.literal_eval(inline_names)
            if isinstance(raw_names, dict):
                return {int(index): str(name) for index, name in raw_names.items()}
            if isinstance(raw_names, list):
                return {index: str(name) for index, name in enumerate(raw_names)}
        else:
            names: dict[int, str] = {}
            for item in lines[line_index + 1 :]:
                if item.strip() and not item.startswith((" ", "\t")):
                    break
                item_match = re.match(r"^\s+(\d+)\s*:\s*(.*?)\s*$", item)
                if item_match:
                    names[int(item_match.group(1))] = item_match.group(2).strip("'\"")
            if names:
                return names
    raise ValueError(f"Class names are missing from {data_yaml}")


def locate_dataset_root(search_root: Path) -> tuple[Path, Path]:
    yaml_files = [*search_root.rglob("data.yaml"), *search_root.rglob("data.yml")]
    for data_yaml in yaml_files:
        root = data_yaml.parent
        has_train = (root / "train" / "images").is_dir()
        has_valid = (
            (root / "valid" / "images").is_dir()
            or (root / "val" / "images").is_dir()
        )
        if has_train and has_valid:
            return root, data_yaml
    raise FileNotFoundError(
        f"Could not find a YOLO dataset with train/images and valid/images under {search_root}"
    )


def safe_extract(archive: zipfile.ZipFile, destination: Path) -> None:
    resolved_destination = destination.resolve()
    for member in archive.infolist():
        member_path = (destination / member.filename).resolve()
        if not member_path.is_relative_to(resolved_destination):
            raise ValueError(f"Unsafe path inside ZIP: {member.filename}")
    archive.extractall(destination)


def choose_tear_zip(explicit_path: Path | None) -> Path:
    if explicit_path:
        path = explicit_path.expanduser().resolve()
        if not path.is_file() or path.suffix.casefold() != ".zip":
            raise FileNotFoundError(f"YOLO ZIP not found: {path}")
        return path

    possible_downloads = [
        Path.home() / "Downloads",
        Path.home() / "İndirilenler",
    ]
    candidates = []
    for folder in possible_downloads:
        if folder.is_dir():
            candidates.extend(
                path for path in folder.glob("*.zip")
                if "wnw" in path.name.casefold()
            )
    if not candidates:
        raise FileNotFoundError(
            "Download the WNW dataset's YOLOv11 ZIP into Downloads, "
            "or pass its path with --tear-zip."
        )
    return max(candidates, key=lambda path: path.stat().st_mtime)


def class_mapping(names: dict[int, str], source: str) -> dict[int, int | None]:
    result: dict[int, int | None] = {}
    for class_id, raw_name in names.items():
        name = normalized_name(raw_name)
        if source == "local" and (
            "missing yarn" in name or "yarn missing" in name
        ):
            result[class_id] = None
        elif any(token in name for token in ("needle", "hole", "tear", "rip")):
            result[class_id] = 0
        elif "stain" in name:
            result[class_id] = 1
        else:
            raise ValueError(
                f"Unrecognized class '{raw_name}' in the {source} dataset. "
                "No annotations have been changed."
            )
    return result


def split_folder(root: Path, split: str) -> str | None:
    names = {
        "train": ("train",),
        "valid": ("valid", "val"),
        "test": ("test",),
    }[split]
    for name in names:
        if (root / name / "images").is_dir():
            return name
    return None


def detection_coordinates(parts: list[str], label_path: Path, line: str) -> list[str]:
    """Return YOLO detection box coordinates from a box row or polygon row."""
    try:
        values = [float(value) for value in parts[1:]]
    except ValueError as error:
        raise ValueError(f"Non-numeric YOLO row in {label_path}: {line}") from error

    if len(values) == 4:
        return [str(value) for value in values]

    if len(values) < 6 or len(values) % 2:
        raise ValueError(f"Invalid YOLO box/polygon row in {label_path}: {line}")

    x_values = values[0::2]
    y_values = values[1::2]
    x_min = max(0.0, min(x_values))
    y_min = max(0.0, min(y_values))
    x_max = min(1.0, max(x_values))
    y_max = min(1.0, max(y_values))
    if x_max <= x_min or y_max <= y_min:
        raise ValueError(f"Degenerate YOLO polygon in {label_path}: {line}")

    return [
        str((x_min + x_max) / 2),
        str((y_min + y_max) / 2),
        str(x_max - x_min),
        str(y_max - y_min),
    ]


def fetch_json(url: str) -> object:
    request = Request(
        url,
        headers={
            "Accept": "application/vnd.mendeley-public-dataset.1+json",
            "User-Agent": "FabricGuard-AI-dataset-preparation/1.0",
        },
    )
    with urlopen(request, timeout=60) as response:
        return json.loads(response.read().decode("utf-8"))


def fetch_file_manifest(split: str) -> list[dict]:
    query = urlencode(
        {
            "folder_id": FABRICSPOT_SPLIT_FOLDERS[split],
            "version": "1",
            "$start": "0",
            "$limit": "1000",
        }
    )
    url = f"https://data.mendeley.com/public-api/datasets/{FABRICSPOT_DATASET_ID}/files?{query}"
    result = fetch_json(url)
    if not isinstance(result, list):
        raise ValueError(f"Unexpected FabricSpotDefect file listing for {split}.")
    return result


def download_source_file(file_info: dict, destination: Path) -> None:
    content = file_info.get("content_details", {})
    url = content.get("download_url")
    if not url:
        raise ValueError(f"No download link for source file {file_info.get('filename')}.")

    expected_size = int(content.get("size", file_info.get("size", 0)))
    expected_hash = content.get("sha256_hash")
    last_error: Exception | None = None
    for attempt in range(3):
        try:
            request = Request(
                url,
                headers={"User-Agent": "FabricGuard-AI-dataset-preparation/1.0"},
            )
            digest = hashlib.sha256()
            total = 0
            with urlopen(request, timeout=90) as response, destination.open("wb") as output:
                while chunk := response.read(1024 * 1024):
                    output.write(chunk)
                    digest.update(chunk)
                    total += len(chunk)
            if expected_size and total != expected_size:
                raise IOError(
                    f"Downloaded size mismatch for {file_info['filename']}: {total} != {expected_size}"
                )
            if expected_hash and digest.hexdigest() != expected_hash:
                raise IOError(f"SHA-256 mismatch for {file_info['filename']}.")
            return
        except (HTTPError, URLError, TimeoutError, OSError) as error:
            last_error = error
            destination.unlink(missing_ok=True)
            if attempt == 2:
                break
    raise RuntimeError(
        f"Could not download {file_info.get('filename')}: {last_error}"
    )


def add_fabricspot_split(
    split: str,
    output_root: Path,
) -> int:
    """Add the original, separately split spot annotations as the stain class."""
    files = fetch_file_manifest(split)
    file_by_name = {item.get("filename"): item for item in files}
    annotation_info = next(
        (item for item in files if item.get("filename") == "_annotations.coco.json"),
        None,
    )
    if annotation_info is None:
        raise FileNotFoundError(f"FabricSpotDefect COCO annotations missing for {split}.")

    source_metadata = output_root / "source_metadata" / "FabricSpotDefect"
    source_metadata.mkdir(parents=True, exist_ok=True)
    annotation_path = source_metadata / f"{split}_annotations.coco.json"
    download_source_file(annotation_info, annotation_path)
    annotation_data = json.loads(annotation_path.read_text(encoding="utf-8"))

    spot_ids = {
        int(category["id"])
        for category in annotation_data.get("categories", [])
        if "spot" in normalized_name(str(category.get("name", "")))
    }
    if not spot_ids:
        raise ValueError(f"No spot category found in FabricSpotDefect {split} annotations.")

    annotations_by_image: dict[int, list[dict]] = {}
    for annotation in annotation_data.get("annotations", []):
        if int(annotation.get("category_id", -1)) in spot_ids:
            annotations_by_image.setdefault(int(annotation["image_id"]), []).append(annotation)

    image_infos = annotation_data.get("images", [])
    if not image_infos:
        raise ValueError(f"No images listed in FabricSpotDefect {split} annotations.")
    for image_info in image_infos:
        name = image_info.get("file_name")
        if name not in file_by_name:
            raise FileNotFoundError(
                f"Annotated FabricSpotDefect image is missing from its {split} folder: {name}"
            )

    target_images = output_root / "images" / split
    target_labels = output_root / "labels" / split
    target_images.mkdir(parents=True, exist_ok=True)
    target_labels.mkdir(parents=True, exist_ok=True)

    def download_one(image_info: dict) -> None:
        source_info = file_by_name[image_info["file_name"]]
        output_name = f"fabricspot__{image_info['file_name']}"
        download_source_file(source_info, target_images / output_name)

    downloaded = 0
    with ThreadPoolExecutor(max_workers=8) as executor:
        futures = [executor.submit(download_one, image_info) for image_info in image_infos]
        for future in as_completed(futures):
            future.result()
            downloaded += 1
            if downloaded % 100 == 0 or downloaded == len(image_infos):
                print(f"FabricSpotDefect {split}: {downloaded}/{len(image_infos)} image")

    box_count = 0
    for image_info in image_infos:
        image_width = int(image_info["width"])
        image_height = int(image_info["height"])
        label_rows: list[str] = []
        for annotation in annotations_by_image.get(int(image_info["id"]), []):
            x, y, width, height = (float(value) for value in annotation["bbox"])
            x_min = min(max(x, 0.0), float(image_width))
            y_min = min(max(y, 0.0), float(image_height))
            x_max = min(max(x + width, 0.0), float(image_width))
            y_max = min(max(y + height, 0.0), float(image_height))
            if x_max <= x_min or y_max <= y_min:
                continue
            center_x = (x_min + x_max) / (2 * image_width)
            center_y = (y_min + y_max) / (2 * image_height)
            box_width = (x_max - x_min) / image_width
            box_height = (y_max - y_min) / image_height
            label_rows.append(
                f"1 {center_x:.8f} {center_y:.8f} {box_width:.8f} {box_height:.8f}"
            )
        output_name = f"fabricspot__{image_info['file_name']}"
        (target_labels / f"{Path(output_name).stem}.txt").write_text(
            "\n".join(label_rows) + ("\n" if label_rows else ""),
            encoding="utf-8",
        )
        box_count += len(label_rows)

    return box_count


def copy_split(
    source_root: Path,
    source_name: str,
    source_classes: dict[int, str],
    id_map: dict[int, int | None],
    split: str,
    output_root: Path,
) -> tuple[Counter, int, int]:
    input_split = split_folder(source_root, split)
    if input_split is None:
        return Counter(), 0, 0

    images_dir = source_root / input_split / "images"
    labels_dir = source_root / input_split / "labels"
    target_images = output_root / "images" / split
    target_labels = output_root / "labels" / split
    target_images.mkdir(parents=True, exist_ok=True)
    target_labels.mkdir(parents=True, exist_ok=True)

    instance_counts: Counter = Counter()
    excluded_only_missing_yarn = 0
    missing_annotation_files = 0

    for image_path in sorted(images_dir.iterdir()):
        if not image_path.is_file() or image_path.suffix.casefold() not in IMAGE_SUFFIXES:
            continue

        label_path = labels_dir / f"{image_path.stem}.txt"
        if not label_path.is_file():
            # An image without a label could be an unannotated defect, so don't
            # silently treat it as a defect-free background sample.
            missing_annotation_files += 1
            continue

        lines = [
            line.strip()
            for line in label_path.read_text(encoding="utf-8-sig").splitlines()
            if line.strip()
        ]
        converted: list[str] = []
        for line in lines:
            parts = line.split()
            if len(parts) < 5:
                raise ValueError(f"Invalid YOLO row in {label_path}: {line}")
            original_id = int(float(parts[0]))
            if original_id not in source_classes:
                raise ValueError(
                    f"Class ID {original_id} is absent from the names list in {source_name}"
                )
            new_id = id_map[original_id]
            if new_id is None:
                continue
            box_coordinates = detection_coordinates(parts, label_path, line)
            converted.append(f"{new_id} " + " ".join(box_coordinates))
            instance_counts[new_id] += 1

        # Images whose only annotations were the removed missing-yarn class
        # must not become false background examples.
        if lines and not converted:
            excluded_only_missing_yarn += 1
            continue

        output_name = f"{source_name}__{image_path.name}"
        shutil.copy2(image_path, target_images / output_name)
        (target_labels / f"{Path(output_name).stem}.txt").write_text(
            "\n".join(converted) + ("\n" if converted else ""),
            encoding="utf-8",
        )

    return instance_counts, excluded_only_missing_yarn, missing_annotation_files


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Prepare a local 2-class FabricGuard YOLO dataset."
    )
    parser.add_argument(
        "--tear-zip",
        type=Path,
        default=None,
        help="Path to the downloaded WNW YOLO ZIP. Defaults to the newest WNW ZIP in Downloads.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help="Output dataset folder. The existing source dataset is never modified.",
    )
    args = parser.parse_args()

    if not LOCAL_DATASET.is_dir():
        raise FileNotFoundError(f"Original dataset not found: {LOCAL_DATASET}")

    tear_zip = choose_tear_zip(args.tear_zip)
    output_root = args.output.expanduser().resolve()
    if output_root.exists():
        raise FileExistsError(
            f"Output folder already exists, leaving it untouched: {output_root}"
        )

    local_root, local_yaml = locate_dataset_root(LOCAL_DATASET)
    local_classes = read_names(local_yaml)
    local_map = class_mapping(local_classes, "local")

    output_root.parent.mkdir(parents=True, exist_ok=True)
    staging_root = output_root.with_name(
        f".{output_root.name}.building"
    )
    if staging_root.exists():
        raise FileExistsError(
            f"Staging folder already exists, leaving it untouched: {staging_root}"
        )
    staging_root.mkdir(parents=True)

    class_totals: Counter = Counter()
    exclusions = Counter()
    missing_labels = Counter()

    with tempfile.TemporaryDirectory(prefix="fabricguard_wnw_") as temp_name:
        extracted = Path(temp_name)
        with zipfile.ZipFile(tear_zip) as archive:
            safe_extract(archive, extracted)
        tear_root, tear_yaml = locate_dataset_root(extracted)
        tear_classes = read_names(tear_yaml)
        tear_map = class_mapping(tear_classes, "tear")

        for split in ("train", "valid", "test"):
            for source_name, root, names, mapping in (
                ("local", local_root, local_classes, local_map),
                ("wnw", tear_root, tear_classes, tear_map),
            ):
                counts, excluded, no_label = copy_split(
                    root, source_name, names, mapping, split, staging_root
                )
                class_totals.update({f"{split}:{class_id}": count for class_id, count in counts.items()})
                exclusions[f"{split}:{source_name}"] += excluded
                missing_labels[f"{split}:{source_name}"] += no_label

    for split in ("train", "valid", "test"):
        spot_boxes = add_fabricspot_split(split, staging_root)
        class_totals[f"{split}:1"] += spot_boxes

    attribution = (
        "FabricSpotDefect: An Annotated Dataset for Identifying Spot Defects in Different Fabric Types\n"
        "Creators: Sumaya, Farzana Islam, Md. Fahad Monir, Ashraful Islam\n"
        "Mendeley Data, Version 1, DOI: https://doi.org/10.17632/6574nhzm8x.1\n"
        "License: CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/)\n"
        "FabricGuard uses only the original train/valid/test images and the spot annotations, mapped to the stain class.\n"
        "The images and COCO annotation files are preserved in this dataset folder.\n"
    )
    (staging_root / "source_metadata" / "FabricSpotDefect" / "ATTRIBUTION.txt").write_text(
        attribution,
        encoding="utf-8",
    )

    if not any(
        "tear" in normalized_name(name) or "rip" in normalized_name(name)
        for name in tear_classes.values()
    ):
        raise ValueError(
            "No tear class was found in the downloaded dataset. "
            f"Prepared files remain in {staging_root}; the original data is unchanged."
        )

    yaml_text = (
        f"path: {json.dumps(output_root.as_posix())}\n"
        "train: images/train\n"
        "val: images/valid\n"
        "test: images/test\n"
        "nc: 2\n"
        "names:\n"
        "  0: hole_or_tear\n"
        "  1: stain\n"
    )
    (staging_root / "data.yaml").write_text(yaml_text, encoding="utf-8")

    shutil.move(str(staging_root), str(output_root))
    print(f"Prepared dataset: {output_root}")
    print("Classes: hole/tear (needle marks merged), stain")
    print("FabricSpotDefect original images were added to all three matching splits as stain examples.")
    print("Images with only missing-yarn labels were excluded rather than mislabeled as clean.")
    for split in ("train", "valid", "test"):
        counts = {
            CLASS_NAMES[class_id]: class_totals.get(f"{split}:{class_id}", 0)
            for class_id in range(len(CLASS_NAMES))
        }
        print(f"{split}: defect boxes={counts}")
    print(f"Excluded missing-yarn-only images: {dict(exclusions)}")
    print(f"Skipped images without label files: {dict(missing_labels)}")


if __name__ == "__main__":
    main()

