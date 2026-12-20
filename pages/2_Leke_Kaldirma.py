"""Leke kaldırma: YOLO lekeyi bulur, piksel tabanlı görüntü işleme kaldırır, YOLO tekrar kontrol eder."""

import sys
from pathlib import Path

import cv2
import numpy as np
import streamlit as st
from PIL import Image, ImageOps
from ultralytics import YOLO

PROJECT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_DIR))

from leke_kaldirma import hala_var, kaldir  # noqa: E402
from leke_turu import ONERI, tahmin_et  # noqa: E402

MODEL_PATH = PROJECT_DIR / "models" / "defect_detector_yolo26n.pt"
STAIN = 1
IMAGE_SIZE = 960
MAX_SIDE = 1600
METHODS = {
    "Otomatik (önerilen)": "otomatik",
    "Doku kopyalama": "doku",
    "OpenCV onarımı (Telea)": "telea",
}

st.set_page_config(page_title="Leke Kaldırma · FabricGuard AI", page_icon="🧵", layout="wide")


@st.cache_resource
def load_model(path, modified_at):
    return YOLO(path)


def clahe(bgr):
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    lab[..., 0] = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(lab[..., 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


def find_stains(model, bgr, threshold):
    result = model.predict(bgr, conf=threshold, imgsz=IMAGE_SIZE, classes=[STAIN], verbose=False)[0]
    return result.boxes.xyxy.cpu().numpy(), result.boxes.conf.cpu().numpy()


def draw_boxes(bgr, boxes, scores=None):
    out = bgr.copy()
    width = max(2, round(max(out.shape[:2]) / 350))
    for i, box in enumerate(boxes):
        x0, y0, x1, y1 = map(int, box)
        cv2.rectangle(out, (x0, y0), (x1, y1), (0, 170, 255), width)
        if scores is not None:
            label = f"Leke %{100 * scores[i]:.0f}"
            cv2.putText(out, label, (x0, max(18, y0 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 4, cv2.LINE_AA)
            cv2.putText(out, label, (x0, max(18, y0 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 200, 255), 2, cv2.LINE_AA)
    return out


def draw_mask(bgr, mask):
    out = bgr.copy()
    selected = mask > 0
    out[selected] = (0.4 * out[selected] + 0.6 * np.array([40, 40, 230])).astype(np.uint8)
    return out


def stamp(bgr):
    out = bgr.copy()
    text = "Onarim onizlemesi"
    scale = max(0.6, max(out.shape[:2]) / 1200)
    cv2.putText(out, text, (12, int(34 * scale)), cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), 4, cv2.LINE_AA)
    cv2.putText(out, text, (12, int(34 * scale)), cv2.FONT_HERSHEY_SIMPLEX, scale, (40, 40, 40), 2, cv2.LINE_AA)
    return out


def rgb(bgr):
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


TYPE_COLORS = {"kahve": "orange", "kan": "red", "mürekkep": "blue", "sos (kimchi)": "orange",
               "kahve veya sos": "orange"}
STEPS = ("Bul (YOLO)", "Maskele", "Kaldır", "Kontrol (YOLO)", "Türü tahmin et")


def crop(bgr, box, pad=0.35):
    h, w = bgr.shape[:2]
    x0, y0, x1, y1 = box
    px, py = (x1 - x0) * pad, (y1 - y0) * pad
    x0, y0 = int(max(0, x0 - px)), int(max(0, y0 - py))
    x1, y1 = int(min(w, x1 + px)), int(min(h, y1 + py))
    return bgr[y0:y1, x0:x1]


st.title("🧽 Leke Kaldırma")
st.markdown("YOLO lekeyi bulur, **piksel tabanlı görüntü işleme** lekeyi maskeler ve fotoğraftan kaldırır, "
            "YOLO sonucu yeniden kontrol eder ve lekenin rengine bakılarak türü tahmin edilir.")
st.markdown("  →  ".join(f":blue-badge[{i}. {adim}]" for i, adim in enumerate(STEPS, 1)))

if not MODEL_PATH.exists():
    st.error(f"YOLO modeli bulunamadı: {MODEL_PATH}")
    st.stop()
model = load_model(str(MODEL_PATH), MODEL_PATH.stat().st_mtime_ns)

with st.sidebar:
    st.header("Ayarlar")
    threshold = st.slider("Leke güven eşiği", 0.05, 0.80, 0.15, 0.05,
                          help="Doğrulama verisinde seçilen varsayılan: 0,15")
    method = METHODS[st.radio("Kaldırma yöntemi", list(METHODS))]
    use_grabcut = st.toggle("Maskeyi GrabCut ile çıkar", value=False,
                            help="Kapalı: renk farkı + Otsu eşikleme. Açık: GrabCut (renk modelleri + graf kesme) "
                                 "lekenin sınırını yeniden çizer. Daha yavaştır.")
    show_clahe = st.toggle("Kontrastı artırılmış görünümü göster (CLAHE)", value=False)
    with st.expander("Nasıl çalışır?", icon=":material/help:"):
        st.markdown(
            "1. **YOLO** lekeyi kutuyla bulur.\n"
            "2. **Maske:** Kutunun içinde her pikselin kumaş renginden farkı (LAB renk uzayı) "
            "hesaplanır; Otsu eşikleme ve morfolojik açma/kapama ile lekenin gerçek şekli çıkarılır. "
            "İsteğe bağlı **GrabCut**: kutu dışı kesin kumaş, Otsu'nun bulduğu yer olası leke kabul edilir; "
            "leke ve kumaş renkleri Gauss karışım modelleriyle öğrenilir, graf kesme sınırı netleştirir.\n"
            "3. **Kaldırma:** *Doku kopyalama* aynı kumaşın lekesiz bir yerinden en uygun parçayı "
            "alır, parlaklığını çevreye eşitler ve kenarlarını yumuşatır. *Telea* maskenin içini "
            "kenardaki renklerle doldurur. *Otomatik* önce dokuyu dener, uygun yer yoksa Telea'yı kullanır.\n"
            "4. **Kontrol:** YOLO onarılmış fotoğrafta aynı yerde leke arar.\n"
            "5. **Leke türü:** Maskedeki pikseller ile çevredeki kumaş karşılaştırılır; lekenin ışığı "
            "hangi renkte emdiği (optik yoğunluk), LAB a/b farkı ve HSV renk tonu çıkarılır. Bu renk "
            "imzası etiketli örneklerle en yakın komşu yöntemiyle karşılaştırılır."
        )
    with st.expander("Başarı ve sınırlar", icon=":material/query_stats:"):
        st.markdown(
            "YOLO'nun leke bulduğu 100 doğrulama fotoğrafında, onarımdan sonra YOLO'nun aynı yerde "
            "leke görmediği fotoğraf sayısı: doku kopyalama **39**, Telea **59**, otomatik **77**. "
            "Otomatik yöntemde maske GrabCut ile çıkarılınca **72** (maske daha dar, ~3 kat yavaş); "
            "bu yüzden GrabCut isteğe bağlıdır.\n\n"
            "- YOLO'nun \"leke yok\" demesi onarımın göze doğal göründüğünü kanıtlamaz; soluk iz kalabilir.\n"
            "- Büyük lekelerde Telea bulanık bir yama bırakabilir.\n"
            "- Desenli kumaşta uygun temiz doku bulmak zordur.\n"
            "- CLAHE görünümü yalnızca gözle incelemek içindir: hazır modele CLAHE'li görüntü vermek "
            "ya da modeli CLAHE ile yeniden eğitmek leke tespitini ölçülebilir biçimde iyileştirmedi.\n"
            "- **Leke türü (ön deneme):** 115 fotoğrafta (75 ayrı kaynak fotoğraf) aynı fotoğrafın kopyaları "
            "dışarıda tutularak ölçüldü: doğruluk **%70** (hep en sık türü söylemek %29). Mürekkep 30/30, "
            "kan 15/21; kahve ile kimchi sosu renkçe çok benzediği için sık karışıyor. Yalnızca bu 4 tür "
            "tanınır; başka bir leke de bunlardan birine benzetilir."
        )

with st.container(border=True):
    source = st.segmented_control("Fotoğraf kaynağı", ("Dosya yükle", "Kamera"), default="Dosya yükle",
                                  required=True)
    if source == "Kamera":
        upload = st.camera_input("Lekeli kumaşın fotoğrafını çekin")
    else:
        upload = st.file_uploader("Lekeli bir kumaş fotoğrafı seçin", type=["jpg", "jpeg", "png"])

if upload is None:
    st.info("Başlamak için lekeli bir kumaş fotoğrafı yükleyin. Düz, iyi ışık almış ve lekeye yakın "
            "çekilmiş fotoğraflarda sonuç daha iyidir.", icon=":material/photo_library:")
    st.stop()

image = ImageOps.exif_transpose(Image.open(upload)).convert("RGB")
image.thumbnail((MAX_SIDE, MAX_SIDE))
bgr = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)

with st.spinner("YOLO lekeleri arıyor..."):
    boxes, scores = find_stains(model, bgr, threshold)

if show_clahe:
    with st.container(border=True):
        st.markdown("**Kontrast görünümü (yalnızca gözle inceleme için)**")
        left, right = st.columns(2)
        left.image(rgb(bgr), caption="Orijinal", width="stretch")
        right.image(rgb(clahe(bgr)), caption="CLAHE ile kontrastı artırılmış", width="stretch")

if not len(boxes):
    st.success("YOLO bu fotoğrafta leke bulmadı. Soluk bir leke varsa soldaki güven eşiğini düşürmeyi deneyin.",
               icon=":material/check_circle:")
    st.image(rgb(bgr), width="stretch")
    st.stop()

with st.spinner("Leke kaldırılıyor..."):
    repaired, mask, used = kaldir(bgr, boxes, method, np.random.default_rng(0),
                                     "grabcut" if use_grabcut else "otsu")

if repaired is None:
    st.error("Bu fotoğrafta doku kopyalama için uygun temiz kumaş bulunamadı. Soldan yöntemi \"Otomatik\" "
             "ya da \"Telea\" yapıp tekrar deneyin.", icon=":material/error:")
    st.image(rgb(draw_boxes(bgr, boxes, scores)), width="stretch")
    st.stop()

after_boxes, _ = find_stains(model, repaired, threshold)
still_there = hala_var(boxes, after_boxes)
used_name = {"doku": "Doku", "telea": "Telea", "doku+telea": "Doku + Telea"}[used]
area = 100 * float((mask > 0).mean())

m1, m2, m3, m4 = st.columns(4)
m1.metric("Bulunan leke", len(boxes), border=True)
m2.metric("Maskelenen alan", f"%{area:.1f}".replace(".", ","), border=True)
m3.metric("Kullanılan yöntem", used_name, border=True,
          help="Doku: aynı kumaştan temiz parça kopyalandı. Telea: kenar renkleriyle dolduruldu.")
m4.metric("YOLO kontrolü", "Leke kaldı" if still_there else "Leke görünmüyor", border=True)

with st.container(border=True):
    st.subheader("Önce / sonra")
    before_col, after_col = st.columns(2)
    before_col.image(rgb(draw_boxes(bgr, boxes, scores)), caption=f"Önce: YOLO {len(boxes)} leke buldu",
                     width="stretch")
    after_col.image(rgb(draw_boxes(repaired, after_boxes)),
                    caption="Sonra: " + ("YOLO hâlâ leke görüyor" if still_there else "YOLO aynı yerde leke görmüyor"),
                    width="stretch")
    if still_there:
        st.warning("YOLO onarılmış fotoğrafta aynı yerde hâlâ leke görüyor. Soldan başka bir yöntem deneyin.",
                   icon=":material/warning:")
    else:
        st.info("YOLO aynı yerde leke görmüyor. Yine de sonucu gözle kontrol edin; soluk iz kalmış olabilir.",
                icon=":material/visibility:")
    with st.expander("Ara adım: piksel tabanlı leke maskesi", icon=":material/layers:"):
        st.image(rgb(draw_mask(bgr, mask)), caption="Kırmızı alan: " + ("GrabCut (GMM + graf kesme)" if use_grabcut
                 else "LAB renk farkı + Otsu eşikleme + morfoloji") + " ile çıkarılan leke pikselleri", width="stretch")
    ok, data = cv2.imencode(".jpg", stamp(repaired), [cv2.IMWRITE_JPEG_QUALITY, 92])
    st.download_button("Onarım önizlemesini indir", data.tobytes(), file_name="onarim_onizlemesi.jpg",
                       mime="image/jpeg", icon=":material/download:", type="primary")
    st.caption("Bu bir önizlemedir; kıyafetin onarılınca nasıl görüneceğini gösterir. Onarılmış fotoğrafı "
               "ilanda gerçek fotoğraf gibi kullanmayın.")

st.subheader("Leke türü tahmini")
st.caption("Ön deneme: yalnızca kahve, kan, mürekkep ve kimchi sosu tanınır; doğruluk yaklaşık %70. "
           "Sonucu bir ipucu olarak görün.")
cols = st.columns(min(3, len(boxes)))
for i, box in enumerate(boxes):
    tur, pay = tahmin_et(bgr, box)
    with cols[i % len(cols)].container(border=True):
        st.image(rgb(crop(bgr, box)), width="stretch")
        if tur is None:
            st.markdown(f"**Leke {i + 1}** :gray-badge[Renk okunamadı]")
            st.caption("Leke çok küçük ya da kumaşla aynı renkte.")
            continue
        st.markdown(f"**Leke {i + 1}** :{TYPE_COLORS.get(tur, 'gray')}-badge[{tur.capitalize()}]")
        for t, p in pay.items():
            st.progress(p, text=f"{t} %{100 * p:.0f}")
        for t in (("kahve", "sos (kimchi)") if tur == "kahve veya sos" else (tur,)):
            st.caption(f":material/lightbulb: **{t.capitalize()}:** {ONERI[t]}")
