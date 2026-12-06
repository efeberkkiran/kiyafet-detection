"""YOLO26n kusur modelini fabricguard_v8 veri setiyle (gerçek kıyafet fotoğrafları dahil) eğitir.

Kontrollü karşılaştırma için önceki v4 ve v5 eğitimleriyle aynı ayarlar ve aynı başlangıç
ağırlığı (önceki 3 sınıflı model) kullanılır; yalnızca veri değişir.

Bu betik test kümesini kullanmaz ve uygulamanın modelini değiştirmez. Yeni
model önce doğrulama bölümünde ölçülür:

    python evaluate_defects.py --weights models/runs/detect/fabricguard_v8_yolo26n_960/weights/best.pt --data datasets/fabricguard_v8/data.yaml --split valid --label v8_960 --imgsz 960

Uygulamaya geçirme ve test kümesindeki nihai ölçüm ayrı ve bilinçli adımlardır.
"""

from pathlib import Path

import torch
from ultralytics import YOLO


PROJECT_DIR = Path(__file__).resolve().parent
DATASET_DIR = PROJECT_DIR / "datasets" / "fabricguard_v8"
DATA_YAML = DATASET_DIR / "data.yaml"
STARTING_WEIGHTS = (
    PROJECT_DIR
    / "models"
    / "archive"
    / "defect_detector_yolo26n_before_hole_tear_merge.pt"
)
RUNS_DIR = PROJECT_DIR / "models" / "runs" / "detect"
RUN_NAME = "fabricguard_v8_yolo26n_960"

EPOCHS = 40
# Erken durdurma kapalı: hazır ağırlıktan başlayan ince ayarda ilk tur yanıltıcı biçimde
# "en iyi" görünüp eğitimi 16. turda kesmişti. v4 eğitimi de 50 turun tamamını çalışmıştı.
PATIENCE = 0
# Küçük yırtık ve lekelerin daha iyi görünmesi için 640 yerine 960 piksel.
IMAGE_SIZE = 960
BATCH_SIZE = 8  # 960 pikselde 6 GB GPU belleğine sığması için
DEVICE = 0 if torch.cuda.is_available() else "cpu"

if not DATA_YAML.is_file():
    raise FileNotFoundError(
        "Temizlenmiş kusur veri seti bulunamadı. Önce proje klasöründe "
        "'python build_dataset_v8.py' komutunu çalıştırın."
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
    # Görüntüler bir kez küçültülüp diske yazılır; büyük FabricSpot fotoğraflarını
    # her turda yeniden açmak eğitimi yavaşlatıyordu.
    cache="disk",
)

best_weights = Path(model.trainer.save_dir) / "weights" / "best.pt"
if not best_weights.is_file():
    raise FileNotFoundError(f"Eğitim tamamlandı ancak best.pt bulunamadı: {best_weights}")

print(f"Eğitim sonuçları: {model.trainer.save_dir}")
print(f"En iyi ağırlık: {best_weights}")
print("Uygulamanın modeli değiştirilmedi; test kümesi kullanılmadı.")
