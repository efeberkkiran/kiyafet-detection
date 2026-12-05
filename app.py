from pathlib import Path

import cv2
import numpy as np
import streamlit as st
import torch
from PIL import Image
from torch import nn
from torchvision import models, transforms
from ultralytics import YOLO


st.set_page_config(
    page_title="FabricGuard AI",
    page_icon="🧵",
    layout="wide",
)

PROJECT_DIR = Path(__file__).resolve().parent
CLASSIFIER_PATH = PROJECT_DIR / "models" / "fabric_classifier.pth"
DEFECT_MODEL_PATH = (
    PROJECT_DIR / "models" / "defect_detector_yolo26n.pt"
)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
YOLO_DEVICE = 0 if torch.cuda.is_available() else "cpu"

FABRIC_NAMES_TR = {
    "cotton": "Pamuk",
    "cotton mixed": "Pamuk karışımlı",
    "denim": "Kot (denim)",
    "polyester": "Polyester",
    "silk": "İpek",
    "viscose": "Viskon",
    "wool": "Yün",
}

DEFECT_NAMES_TR = {
    "needle mark defect": "Delik / yırtık",
    "hole defect": "Delik / yırtık",
    "missing yarn defect": "Eksik iplik",
    "stain defect": "Leke",
    "hole": "Delik / yırtık",
    "hole_or_tear": "Delik / yırtık",
    "damage": "Delik / yırtık",
    "stain": "Leke",
    "tear": "Delik / yırtık",
}


def translate_fabric_name(name):
    return FABRIC_NAMES_TR.get(name.strip().casefold(), name)


def translate_defect_name(name):
    return DEFECT_NAMES_TR.get(name.strip().casefold(), name)


def is_removed_defect(name):
    normalized = name.strip().casefold()
    return "missing yarn" in normalized or "yarn missing" in normalized


def find_main_color(image):
    width, height = image.size
    center = image.crop((
        int(width * 0.2),
        int(height * 0.2),
        int(width * 0.8),
        int(height * 0.8),
    )).resize((100, 100))

    pixels = np.array(center, dtype=np.float32).reshape(-1, 3)
    criteria = (
        cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER,
        20,
        1.0,
    )

    cv2.setRNGSeed(42)
    _, labels, centers = cv2.kmeans(
        pixels, 3, None, criteria, 5, cv2.KMEANS_PP_CENTERS
    )

    counts = np.bincount(labels.flatten())
    rgb = np.clip(centers[counts.argmax()], 0, 255).astype(np.uint8)
    red, green, blue = [int(value) for value in rgb]
    hex_color = f"#{red:02X}{green:02X}{blue:02X}"

    hue, saturation, brightness = cv2.cvtColor(
        np.uint8([[rgb]]), cv2.COLOR_RGB2HSV
    )[0][0]

    if saturation < 35:
        color_name = (
            "Siyah" if brightness < 60
            else "Beyaz" if brightness > 200
            else "Gri"
        )
    elif hue < 8 or hue >= 170:
        color_name = "Kırmızı"
    elif hue < 22:
        color_name = "Kahverengi" if brightness < 150 else "Turuncu"
    elif hue < 35:
        color_name = "Sarı"
    elif hue < 85:
        color_name = "Yeşil"
    elif hue < 100:
        color_name = "Turkuaz"
    elif hue < 130:
        color_name = "Mavi"
    elif hue < 155:
        color_name = "Mor"
    else:
        color_name = "Pembe"

    return color_name, hex_color, red, green, blue


@st.cache_resource
def load_classifier():
    checkpoint = torch.load(
        CLASSIFIER_PATH,
        map_location=DEVICE,
        weights_only=True,
    )
    class_names = checkpoint["classes"]

    model = models.resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, len(class_names))
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(DEVICE)
    model.eval()

    return model, class_names


@st.cache_resource
def load_defect_detector(model_path, modified_at):
    return YOLO(model_path)


st.title("🧵 FabricGuard AI")
st.caption("Kumaş türü, renk ve kusur analizi")

if not CLASSIFIER_PATH.exists():
    st.error("Kumaş sınıflandırma modeli bulunamadı.")
    st.stop()

if not DEFECT_MODEL_PATH.exists():
    st.error(f"YOLO modeli bulunamadı: {DEFECT_MODEL_PATH}")
    st.stop()

classifier, fabric_classes = load_classifier()
defect_detector = load_defect_detector(
    str(DEFECT_MODEL_PATH),
    DEFECT_MODEL_PATH.stat().st_mtime_ns,
)

raw_defect_names = defect_detector.names
name_items = (
    raw_defect_names.items()
    if isinstance(raw_defect_names, dict)
    else enumerate(raw_defect_names)
)
name_items = list(name_items)
translated_defect_names = {
    int(class_id): translate_defect_name(class_name)
    for class_id, class_name in name_items
}
raw_name_by_id = {
    int(class_id): class_name
    for class_id, class_name in name_items
}
visible_defect_class_ids = [
    class_id
    for class_id, class_name in raw_name_by_id.items()
    if not is_removed_defect(class_name)
]
visible_defect_names = list(dict.fromkeys(
    translated_defect_names[class_id]
    for class_id in visible_defect_class_ids
))

st.markdown(
    "**Tanıyabildiği kumaş türleri:** "
    + " · ".join(translate_fabric_name(name) for name in fabric_classes)
)
st.markdown(
    "**Tanıyabildiği kusurlar:** " + " · ".join(visible_defect_names)
)

st.warning(
    "Kusur tespiti deneysel bir tahmindir; küçük kusurlar kaçabilir veya "
    "yanlış işaretlenebilir."
)
if any(is_removed_defect(name) for name in raw_name_by_id.values()):
    st.caption(
        "Eksik iplik sınıfı eski ağırlıklarda bulunduğu için tahminlerden gizleniyor; "
        "yeni eğitimde bu sınıf kaldırılacak."
    )
if not any(name in visible_defect_names for name in ("Delik / yırtık", "Yırtık")):
    st.caption(
        "Delik / yırtık tahmini, yeni kusur modeli eğitilince kullanılabilir olacak."
    )

uploaded_file = st.file_uploader(
    "Bir kumaş fotoğrafı seç",
    type=["jpg", "jpeg", "png"],
)

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")
    color_name, hex_color, red, green, blue = find_main_color(image)

    preprocess = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=(0.485, 0.456, 0.406),
            std=(0.229, 0.224, 0.225),
        ),
    ])

    image_tensor = preprocess(image).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        scores = torch.softmax(classifier(image_tensor), dim=1)[0]

    top_scores, top_indices = torch.topk(
        scores, min(3, len(fabric_classes))
    )

    image_column, details_column = st.columns(2, gap="medium")

    with image_column:
        st.subheader("Kusur tahmini")
        confidence_threshold = st.slider(
            "Güven eşiği",
            min_value=0.05,
            max_value=0.80,
            value=0.25,
            step=0.05,
        )

    with st.spinner("Kusurlar aranıyor..."):
        detection = defect_detector.predict(
            source=image,
            conf=confidence_threshold,
            classes=visible_defect_class_ids,
            device=YOLO_DEVICE,
            verbose=False,
        )[0]

    detection.names = translated_defect_names
    annotated_image = detection.plot(pil=True)

    with image_column:
        st.image(
            annotated_image,
            caption="Fotoğraf ve YOLO işaretlemeleri",
            width=520,
            alt="Kusur tahmin kutuları çizilmiş kumaş fotoğrafı",
        )

    with details_column:
        st.subheader("Kumaş türü tahmini")
        best_class = translate_fabric_name(
            fabric_classes[top_indices[0].item()]
        )
        best_score = top_scores[0].item()

        st.success(f"En yakın sınıf: **{best_class}**")
        st.metric("Model skoru", f"%{best_score * 100:.1f}")

        with st.expander("Diğer kumaş olasılıkları"):
            for score, index in zip(top_scores, top_indices):
                st.write(
                    f"- {translate_fabric_name(fabric_classes[index.item()])}: "
                    f"%{score.item() * 100:.1f}"
                )

        st.subheader("Baskın renk")
        st.markdown(
            f"""
            <div style="
                background-color: {hex_color};
                color: white;
                padding: 10px;
                border-radius: 8px;
                text-shadow: 1px 1px 3px #333;
            ">
                {color_name} · {hex_color}
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.caption(f"RGB: {red}, {green}, {blue}")

        st.subheader("Kusur sonucu")
        if detection.boxes is not None and len(detection.boxes) > 0:
            for box in detection.boxes:
                class_id = int(box.cls.item())
                score = float(box.conf.item())
                st.write(
                    f"- {translated_defect_names[class_id]} "
                    f"(model skoru: %{score * 100:.1f})"
                )
        else:
            st.warning(
                "Bu fotoğrafta kusur bulunamadı. Bu sonuç, kumaşın kesinlikle "
                "kusursuz olduğu anlamına gelmez."
            )

st.caption(
    "Kumaşın gerçek yaşı veya kullanım geçmişi yalnızca fotoğraftan "
    "kesin olarak belirlenemez."
)
