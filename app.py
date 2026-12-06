import subprocess
import sys
from pathlib import Path

from streamlit import runtime

# "python app.py" veya VS Code'daki Run düğmesiyle çalıştırılınca uygulamayı
# Streamlit ile yeniden başlatır. Streamlit içinden (yerelde ya da Streamlit
# Cloud'da) çalışırken bu blok atlanır.
if __name__ == "__main__" and not runtime.exists():
    sys.exit(subprocess.call(
        [sys.executable, "-m", "streamlit", "run", str(Path(__file__).resolve())]
    ))

import csv
import io
from datetime import datetime

import cv2
import numpy as np
import streamlit as st
import torch
from PIL import Image, ImageOps
from torch import nn
from torchvision import models, transforms
from ultralytics import YOLO

from fabricguard_inference import predict


st.set_page_config(
    page_title="FabricGuard AI",
    page_icon="🧵",
    layout="wide",
)

PROJECT_DIR = Path(__file__).resolve().parent
CLASSIFIER_PATH = PROJECT_DIR / "models" / "fabric_classifier.pth"
DEFECT_MODEL_PATH = PROJECT_DIR / "models" / "defect_detector_yolo26n.pt"

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
YOLO_DEVICE = 0 if torch.cuda.is_available() else "cpu"
# Kusur modeli 960 piksel ile eğitildi; tahmin de aynı boyutta yapılır.
DEFECT_IMAGE_SIZE = 960
# Doğrulama bölümünde ölçülerek seçilen varsayılan güven eşikleri
# (evaluate_consistency.py, models/consistency.csv): kusurlu fotoğrafların
# %77,5'inde uyarı, kusursuz fotoğrafların %2,4'ünde yanlış alarm.
DEFAULT_THRESHOLDS = {"Delik / yırtık": 0.20, "Leke": 0.15}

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

# Uygulamadaki kusur modelinin doğrulama bölümünde ölçülen başarısı
# (evaluate_defects.py, models/evaluations.csv). Model değişince güncellenir.
MODEL_REPORT = (
    "Ölçüm: fabricguard_v8 test bölümü (940 fotoğraf). Model bu fotoğrafları ve "
    "benzerlerini eğitimde hiç görmedi; test bölümü yalnızca bu son ölçümde kullanıldı.\n\n"
    "| | Delik / yırtık | Leke | Herhangi kusur |\n|---|---|---|---|\n"
    "| Kusurlu fotoğrafta uyarı verme | %87,4 | %68,5 | %81,5 |\n"
    "| Kusursuz fotoğrafta yanlış alarm | %6,3 | %2,8 | %4,0 |\n"
    "| Fotoğraf çevrilince/aydınlatılınca kararın aynı kalması | %93,4 | %93,6 | %90,7 |\n"
    "| mAP50 (kutunun doğru yerde çizilmesi) | %56,5 | %17,2 | %36,8 |\n\n"
    "Varsayılan eşiklerle ölçülmüştür. Önceki model aynı testte kusurlu fotoğrafların "
    "%62,7'sinde uyarı veriyordu (mAP50 %28,9). **Leke kutularının yeri az "
    "isabetlidir**; işaretlenen lekeleri gözle doğrulayın."
)

PREPROCESS = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
])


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
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 1.0)

    cv2.setRNGSeed(42)
    _, labels, centers = cv2.kmeans(pixels, 3, None, criteria, 5, cv2.KMEANS_PP_CENTERS)

    counts = np.bincount(labels.flatten())
    rgb = np.clip(centers[counts.argmax()], 0, 255).astype(np.uint8)
    red, green, blue = [int(value) for value in rgb]
    hex_color = f"#{red:02X}{green:02X}{blue:02X}"

    hue, saturation, brightness = cv2.cvtColor(np.uint8([[rgb]]), cv2.COLOR_RGB2HSV)[0][0]

    if saturation < 35:
        color_name = "Siyah" if brightness < 60 else "Beyaz" if brightness > 200 else "Gri"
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

    return color_name, hex_color, (red, green, blue)


def region_name(x_center, y_center):
    """Kutunun merkezini 3x3 ızgarada Türkçe konum adına çevirir."""
    rows = ("Üst", "Orta", "Alt")
    cols = ("sol", "orta", "sağ")
    row = rows[min(int(y_center * 3), 2)]
    col = cols[min(int(x_center * 3), 2)]
    if row == "Orta" and col == "orta":
        return "Merkez"
    return f"{row} {col}"


@st.cache_resource
def load_classifier():
    checkpoint = torch.load(CLASSIFIER_PATH, map_location=DEVICE, weights_only=True)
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


def analyze(image, thresholds):
    """Tek bir fotoğraf için kumaş türü, renk ve kusur sonuçlarını döndürür.

    thresholds: Türkçe kusur adına göre güven eşiği, ör. {"Leke": 0.15}.
    """
    with torch.no_grad():
        scores = torch.softmax(classifier(PREPROCESS(image).unsqueeze(0).to(DEVICE)), dim=1)[0]
    top_scores, top_indices = torch.topk(scores, min(3, len(fabric_classes)))
    fabric_top = [
        (translate_fabric_name(fabric_classes[index.item()]), score.item())
        for score, index in zip(top_scores, top_indices)
    ]

    detection = predict(
        defect_detector,
        image,
        {i: thresholds.get(translated_defect_names[i], 0.25) for i in visible_defect_class_ids},
        DEFECT_IMAGE_SIZE,
        YOLO_DEVICE,
        classes=visible_defect_class_ids,
    )
    detection.names = translated_defect_names

    defects = []
    if detection.boxes is not None:
        for box in detection.boxes:
            x_center, y_center, box_w, box_h = box.xywhn[0].tolist()
            defects.append({
                "Kusur": translated_defect_names[int(box.cls.item())],
                "Model skoru (%)": round(float(box.conf.item()) * 100, 1),
                "Konum": region_name(x_center, y_center),
                "Alan (%)": round(box_w * box_h * 100, 2),
            })
    defects.sort(key=lambda row: -row["Model skoru (%)"])

    return {
        "fabric_top": fabric_top,
        "color": find_main_color(image),
        "defects": defects,
        "annotated": detection.plot(pil=True),
    }


def count_by_class(defects):
    return {name: sum(row["Kusur"] == name for row in defects) for name in visible_defect_names}


def area_by_class(defects):
    """Kutuların fotoğraf alanına oranının sınıf başına toplamı (üst sınır %100).

    Kutu dikdörtgen olduğu için gerçek kusur alanından büyüktür; değer yaklaşıktır.
    """
    return {
        name: min(100.0, sum((row["Alan (%)"] for row in defects if row["Kusur"] == name), 0.0))
        for name in visible_defect_names
    }


def image_bytes(image):
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def summary_csv(rows):
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=list(rows[0].keys()))
    writer.writeheader()
    writer.writerows(rows)
    # Excel'in Türkçe karakterleri doğru açması için UTF-8 BOM eklenir.
    return ("﻿" + buffer.getvalue()).encode("utf-8")


def text_report(file_name, result, threshold):
    fabric, fabric_score = result["fabric_top"][0]
    color_name, hex_color, _ = result["color"]
    lines = [
        "FabricGuard AI analiz raporu",
        f"Tarih: {datetime.now():%d.%m.%Y %H:%M}",
        f"Dosya: {file_name}",
        "Güven eşikleri: " + ", ".join(f"{name} {value:.2f}" for name, value in threshold.items()),
        "",
        f"Kumaş türü tahmini: {fabric} (model skoru %{fabric_score * 100:.1f})",
        f"Baskın renk: {color_name} ({hex_color})",
        "",
        f"Bulunan kusur sayısı: {len(result['defects'])}",
    ]
    for name, area in area_by_class(result["defects"]).items():
        lines.append(f"Yaklaşık {name.lower()} alanı: fotoğrafın %{area:.1f}'i")
    for row in result["defects"]:
        lines.append(
            f"- {row['Kusur']}: model skoru %{row['Model skoru (%)']}, "
            f"konum {row['Konum']}, fotoğrafın %{row['Alan (%)']} kadarı"
        )
    lines += [
        "",
        "Not: Sonuçlar deneysel model tahminleridir. Kusur bulunmaması, kumaşın",
        "kesinlikle kusursuz olduğu anlamına gelmez.",
    ]
    return "\n".join(lines).encode("utf-8")


def show_single_result(file_name, image, result, threshold):
    defects = result["defects"]
    counts = count_by_class(defects)
    fabric, fabric_score = result["fabric_top"][0]

    if defects:
        st.error(
            f"{len(defects)} olası kusur işaretlendi. Fotoğraftaki kutuları kontrol edin.",
            icon=":material/report:",
        )
    else:
        st.success(
            "Bu güven eşiğinde kusur bulunamadı. Bu sonuç, kumaşın kesinlikle kusursuz "
            "olduğu anlamına gelmez.",
            icon=":material/check_circle:",
        )
    if counts.get("Leke"):
        st.caption(
            ":material/info: Leke tespiti delik / yırtığa göre daha zayıftır. İşaretlenen "
            "lekeleri gözle doğrulayın; gölge, desen veya kırışıklık leke sanılabilir."
        )
    elif "Leke" in counts:
        st.caption(
            ":material/info: Soluk veya küçük lekeler kaçabilir. Leke arıyorsanız kumaşı "
            "yakından ve iyi ışıkta fotoğraflayın ya da güven eşiğini düşürün."
        )

    areas = area_by_class(defects)
    metric_row = st.columns(2 + len(counts))
    metric_row[0].metric("Toplam kusur", len(defects), border=True)
    for column, (name, count) in zip(metric_row[1:], counts.items()):
        column.metric(
            name, count, f"alanın ~%{areas[name]:.1f}'i", delta_color="off", delta_arrow="off",
            border=True,
            help="Kutuların kapladığı alanın fotoğrafa oranı. Kutu dikdörtgen olduğu için "
                 "gerçek kusur alanından biraz büyüktür; yaklaşık bir değerdir.",
        )
    metric_row[-1].metric("Kumaş türü", fabric, f"skor %{fabric_score * 100:.0f}",
                          delta_color="off", border=True)

    image_column, details_column = st.columns(2, gap="medium")

    with image_column:
        view = st.segmented_control(
            "Görünüm",
            ("İşaretli", "Orijinal"),
            default="İşaretli",
            required=True,
            key=f"view_{file_name}",
        )
        shown = result["annotated"] if view == "İşaretli" else image
        st.image(
            shown,
            width="stretch",
            alt="Kusur tahmin kutuları çizilmiş kumaş fotoğrafı",
        )
        st.download_button(
            "İşaretli fotoğrafı indir",
            data=image_bytes(result["annotated"]),
            file_name=f"{Path(file_name).stem}_fabricguard.png",
            mime="image/png",
            icon=":material/download:",
            width="stretch",
        )

    with details_column:
        st.subheader("Kusurlar")
        if defects:
            st.dataframe(
                defects,
                hide_index=True,
                column_config={
                    "Model skoru (%)": st.column_config.ProgressColumn(
                        "Model skoru", format="%.1f%%", min_value=0, max_value=100
                    ),
                    "Alan (%)": st.column_config.NumberColumn(
                        "Alan", help="Kutunun fotoğraf alanına oranı", format="%.2f%%"
                    ),
                },
            )
            st.caption(
                "Model skoru, modelin o kutudan ne kadar emin olduğunu gösterir; "
                "doğruluk oranı değildir."
            )
        else:
            st.caption("İşaretlenen kusur yok.")

        st.subheader("Kumaş türü")
        for name, score in result["fabric_top"]:
            st.progress(score, text=f"{name}: %{score * 100:.1f}")

        st.subheader("Baskın renk")
        color_name, hex_color, (red, green, blue) = result["color"]
        st.color_picker(
            f"{color_name} · {hex_color} · RGB {red}, {green}, {blue}",
            value=hex_color,
            disabled=True,
            key=f"color_{file_name}",
        )

        st.download_button(
            "Analiz raporunu indir (.txt)",
            data=text_report(file_name, result, threshold),
            file_name=f"{Path(file_name).stem}_rapor.txt",
            mime="text/plain",
            icon=":material/description:",
            width="stretch",
        )


# ---------------------------------------------------------------- Arayüz

st.title("🧵 FabricGuard AI")
st.caption("Kumaş fotoğrafından kusur tespiti, kumaş türü ve baskın renk analizi")

if not CLASSIFIER_PATH.exists():
    st.error("Kumaş sınıflandırma modeli bulunamadı.")
    st.stop()
if not DEFECT_MODEL_PATH.exists():
    st.error(f"YOLO modeli bulunamadı: {DEFECT_MODEL_PATH}")
    st.stop()

classifier, fabric_classes = load_classifier()
defect_detector = load_defect_detector(str(DEFECT_MODEL_PATH), DEFECT_MODEL_PATH.stat().st_mtime_ns)

raw_defect_names = defect_detector.names
name_items = list(
    raw_defect_names.items() if isinstance(raw_defect_names, dict) else enumerate(raw_defect_names)
)
translated_defect_names = {int(i): translate_defect_name(n) for i, n in name_items}
visible_defect_class_ids = [int(i) for i, n in name_items if not is_removed_defect(n)]
visible_defect_names = list(dict.fromkeys(translated_defect_names[i] for i in visible_defect_class_ids))

with st.sidebar:
    st.header("Ayarlar")
    st.caption(
        "Güven eşiği: model skoru bu değerin altında kalan kutular gösterilmez. Düşük eşik "
        "daha çok kusur yakalar ama yanlış alarmı artırır. Eşik modeli iyileştirmez, "
        "yalnızca sonuçları süzer. Varsayılanlar doğrulama verisinde ölçülerek seçildi."
    )
    threshold = {
        name: st.slider(
            f"{name} eşiği",
            min_value=0.05,
            max_value=0.80,
            value=DEFAULT_THRESHOLDS.get(name, 0.25),
            step=0.05,
            key=f"threshold_{name}",
        )
        for name in visible_defect_names
    }
    st.caption(
        "**Tanıyabildiği kusurlar:** " + " · ".join(visible_defect_names)
        + "\n\n**Kumaş türleri:** "
        + " · ".join(translate_fabric_name(n) for n in fabric_classes)
    )
    with st.expander("Nasıl kullanılır?", icon=":material/help:"):
        st.markdown(
            "1. Kumaşı iyi ışıkta, düz ve yakından fotoğraflayın.\n"
            "2. Bir veya birden çok fotoğraf yükleyin ya da kamerayla çekin.\n"
            "3. İşaretli kutuları kontrol edin; gerekirse güven eşiğini değiştirin.\n"
            "4. Sonucu fotoğraf veya rapor olarak indirin."
        )
    with st.expander("Model başarısı", icon=":material/query_stats:"):
        st.markdown(MODEL_REPORT)
    with st.expander("Sınırlamalar", icon=":material/info:"):
        st.markdown(
            "- Kusur tespiti deneysel bir tahmindir; küçük kusurlar kaçabilir veya "
            "yanlış işaretlenebilir. Leke tespiti delik / yırtığa göre daha zayıftır.\n"
            "- İğne izleri proje kapsamı dışındadır.\n"
            "- Kumaşın gerçek yaşı veya kullanım geçmişi yalnızca fotoğraftan "
            "kesin olarak belirlenemez."
        )

source = st.segmented_control(
    "Fotoğraf kaynağı",
    ("Dosya yükle", "Kamera"),
    default="Dosya yükle",
    required=True,
    format_func=lambda s: f":material/upload: {s}" if s == "Dosya yükle" else f":material/photo_camera: {s}",
)

if source == "Kamera":
    shot = st.camera_input("Kumaşın fotoğrafını çekin")
    files = [shot] if shot is not None else []
else:
    files = st.file_uploader(
        "Bir veya birden çok kumaş fotoğrafı seçin",
        type=["jpg", "jpeg", "png"],
        accept_multiple_files=True,
    ) or []

if not files:
    st.info(
        "Başlamak için bir kumaş fotoğrafı yükleyin. Birden çok fotoğraf seçerseniz "
        "hepsi için özet tablo oluşturulur.",
        icon=":material/photo_library:",
    )
    st.stop()

results = {}
progress = st.progress(0.0, text="Fotoğraflar inceleniyor...") if len(files) > 1 else None
with st.spinner("Kusurlar aranıyor..."):
    for index, file in enumerate(files):
        # Telefon fotoğraflarındaki EXIF yönü uygulanır; aksi halde görsel yan dönebilir.
        image = ImageOps.exif_transpose(Image.open(file)).convert("RGB")
        results[file.name] = (image, analyze(image, threshold))
        if progress:
            progress.progress((index + 1) / len(files), text=f"{index + 1}/{len(files)} fotoğraf incelendi")
if progress:
    progress.empty()

if len(results) == 1:
    name, (image, result) = next(iter(results.items()))
    show_single_result(name, image, result, threshold)
else:
    summary = []
    for name, (_, result) in results.items():
        counts = count_by_class(result["defects"])
        summary.append({
            "Dosya": name,
            "Durum": "Kusur var" if result["defects"] else "Kusur bulunamadı",
            **counts,
            **{f"{name} alanı (%)": round(area, 1) for name, area in area_by_class(result["defects"]).items()},
            "Kumaş türü": result["fabric_top"][0][0],
            "Baskın renk": result["color"][0],
        })

    flagged = sum(row["Durum"] == "Kusur var" for row in summary)
    row = st.columns(3)
    row[0].metric("İncelenen fotoğraf", len(summary), border=True)
    row[1].metric("Kusur işaretlenen", flagged, border=True)
    row[2].metric("Kusur bulunamayan", len(summary) - flagged, border=True)

    st.subheader("Özet")
    st.dataframe(summary, hide_index=True)
    st.download_button(
        "Özeti indir (.csv)",
        data=summary_csv(summary),
        file_name="fabricguard_ozet.csv",
        mime="text/csv",
        icon=":material/download:",
    )

    st.subheader("Fotoğraf ayrıntısı")
    selected = st.selectbox("İncelenecek fotoğraf", list(results))
    image, result = results[selected]
    show_single_result(selected, image, result, threshold)
