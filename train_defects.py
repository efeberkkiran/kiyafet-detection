from pathlib import Path
from shutil import copy2

import torch
from ultralytics import YOLO


PROJECT_DIR = Path(__file__).resolve().parent
DATASET_DIR = PROJECT_DIR / "datasets" / "fabricguard_v2"
DATA_YAML = DATASET_DIR / "data.yaml"
STARTING_WEIGHTS = PROJECT_DIR / "models" / "pretrained" / "yolo26n.pt"
APP_MODEL = PROJECT_DIR / "models" / "defect_detector_yolo26n.pt"
BACKUP_MODEL = (
    PROJECT_DIR
    / "models"
    / "archive"
    / "defect_detector_yolo26n_before_class_cleanup.pt"
)
RUNS_DIR = PROJECT_DIR / "models" / "runs" / "detect"
RUN_NAME = "fabricguard_v2_yolo26n"

EPOCHS = 80
PATIENCE = 20
IMAGE_SIZE = 640
BATCH_SIZE = 8
DEVICE = 0 if torch.cuda.is_available() else "cpu"

if not DATA_YAML.is_file():
    raise FileNotFoundError(
        "Hazırlanmış kusur veri seti bulunamadı. Önce proje klasöründe "
        "'python prepare_defect_dataset.py' komutunu çalıştırın."
    )
if not STARTING_WEIGHTS.is_file():
    raise FileNotFoundError(f"Başlangıç YOLO26n ağırlığı bulunamadı: {STARTING_WEIGHTS}")

RUNS_DIR.mkdir(parents=True, exist_ok=True)
model = YOLO(str(STARTING_WEIGHTS))
model.train(
    data=str(DATA_YAML),
    epochs=EPOCHS,
    patience=PATIENCE,
    imgsz=IMAGE_SIZE,
    batch=BATCH_SIZE,
    device=DEVICE,
    workers=0,
    project=str(RUNS_DIR),
    name=RUN_NAME,
    seed=42,
    close_mosaic=10,
)

run_dir = Path(model.trainer.save_dir)
best_weights = run_dir / "weights" / "best.pt"
if not best_weights.is_file():
    raise FileNotFoundError(f"Eğitim tamamlandı ancak best.pt bulunamadı: {best_weights}")

best_model = YOLO(str(best_weights))
test_metrics = best_model.val(
    data=str(DATA_YAML),
    split="test",
    imgsz=IMAGE_SIZE,
    batch=BATCH_SIZE,
    device=DEVICE,
    workers=0,
    project=str(RUNS_DIR),
    name=f"{RUN_NAME}_test",
)

if APP_MODEL.is_file() and not BACKUP_MODEL.exists():
    BACKUP_MODEL.parent.mkdir(parents=True, exist_ok=True)
    copy2(APP_MODEL, BACKUP_MODEL)

copy2(best_weights, APP_MODEL)
print(f"Eğitim sonuçları: {run_dir}")
print(f"Test sonuçları: {RUNS_DIR / f'{RUN_NAME}_test'}")
print(f"Test mAP50: %{test_metrics.box.map50 * 100:.1f}")
print(f"Test mAP50-95: %{test_metrics.box.map * 100:.1f}")
print(f"Uygulamanın yeni modeli: {APP_MODEL}")
if BACKUP_MODEL.is_file():
    print(f"Önceki model yedeği: {BACKUP_MODEL}")
