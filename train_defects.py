"""YOLO26n kusur modelini temizlenmiş fabricguard_v5 veri setiyle eğitir.

Kontrollü karşılaştırma için önceki v4 eğitimiyle aynı ayarlar ve aynı başlangıç
ağırlığı (önceki 3 sınıflı model) kullanılır; yalnızca veri değişir.

Bu betik test kümesini kullanmaz ve uygulamanın modelini değiştirmez. Yeni
model önce doğrulama bölümünde ölçülür:

    python evaluate_defects.py --weights models/runs/detect/fabricguard_v5_finetune_yolo26n/weights/best.pt --data datasets/fabricguard_v5/data.yaml --split valid --label v5_finetune

Uygulamaya geçirme ve test kümesindeki nihai ölçüm ayrı ve bilinçli adımlardır.
"""

from pathlib import Path

import torch
from ultralytics import YOLO


PROJECT_DIR = Path(__file__).resolve().parent
DATASET_DIR = PROJECT_DIR / "datasets" / "fabricguard_v5"
DATA_YAML = DATASET_DIR / "data.yaml"
STARTING_WEIGHTS = (
    PROJECT_DIR
    / "models"
    / "archive"
    / "defect_detector_yolo26n_before_hole_tear_merge.pt"
)
RUNS_DIR = PROJECT_DIR / "models" / "runs" / "detect"
RUN_NAME = "fabricguard_v5_finetune_yolo26n"

EPOCHS = 50
PATIENCE = 15
IMAGE_SIZE = 640
BATCH_SIZE = 16
DEVICE = 0 if torch.cuda.is_available() else "cpu"

if not DATA_YAML.is_file():
    raise FileNotFoundError(
        "Temizlenmiş kusur veri seti bulunamadı. Önce proje klasöründe "
        "'python build_dataset_v5.py' komutunu çalıştırın."
    )
if not STARTING_WEIGHTS.is_file():
    raise FileNotFoundError(f"Başlangıç ağırlığı bulunamadı: {STARTING_WEIGHTS}")
if (RUNS_DIR / RUN_NAME).exists():
    raise FileExistsError(
        f"Bu ada sahip bir eğitim klasörü zaten var: {RUNS_DIR / RUN_NAME}. "
        "Üzerine yazmamak için RUN_NAME değerini değiştirin."
    )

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

best_weights = Path(model.trainer.save_dir) / "weights" / "best.pt"
if not best_weights.is_file():
    raise FileNotFoundError(f"Eğitim tamamlandı ancak best.pt bulunamadı: {best_weights}")

print(f"Eğitim sonuçları: {model.trainer.save_dir}")
print(f"En iyi ağırlık: {best_weights}")
print("Uygulamanın modeli değiştirilmedi; test kümesi kullanılmadı.")
