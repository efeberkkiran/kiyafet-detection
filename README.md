# FabricGuard AI

FabricGuard AI, kumaş türünü sınıflandırır; fotoğraftaki baskın rengi bulur ve kumaş kusurlarını işaretler.

## Modeller

- `models/fabric_classifier.pth`: Kumaş türü sınıflandırıcısı (CNN/ResNet18).
- `models/defect_detector_yolo26n.pt`: Uygulamanın kullandığı YOLO26n kusur modeli.
- `models/pretrained/yolo26n.pt`: Kusur modelini eğitirken kullanılan başlangıç ağırlıkları.
- `models/archive/`: Yeniden eğitimden önce saklanan eski model yedekleri.
- `models/runs/detect/`: Eğitim kayıtları, grafikler ve `best.pt` ağırlıkları.

## Kusur sınıfları

Uygulamanın hedef sınıfları:

1. Delik (iğne izi bu sınıfa birleştirilir)
2. Leke
3. Yırtık

Eksik iplik sınıfı bu sürümden çıkarılmıştır. Yalnızca eksik iplik etiketi bulunan eski veri fotoğrafları, yanlışlıkla kusursuz örnek sayılmamaları için yeni eğitim kopyasına alınmaz. Orijinal veri seti olduğu gibi korunur.

Yırtık örnekleri, Roboflow Universe'teki [WNW veri setinin 1. sürümünden](https://universe.roboflow.com/michaels-workspace-nulps/wnw-mu8jd/dataset/1) alınır. Veri seti `CC BY 4.0` lisansını belirtir.

## Kusur veri setini hazırlama

İndirilen `WNW.v1i.yolov11.zip` dosyasını `İndirilenler` klasöründe tutun. Proje klasöründeki VS Code terminalinde:

    python prepare_defect_dataset.py

Betik, özgün veri setlerini değiştirmeden `datasets/fabricguard_v2/` altında yeni bir kopya oluşturur. Eski çokgen etiketlerini YOLO kutularına çevirir; iğne izi ile deliği birleştirir; sınıfları Delik, Leke ve Yırtık olarak yazar.

## Kusur modelini yerel olarak eğitme

Veri seti hazırlandıktan sonra proje klasöründe:

    python train_defects.py

Eğitim, YOLO26n başlangıç ağırlıklarıyla en fazla 80 tur sürer ve gelişme durursa erken durur. Son model ayrı test bölümünde ölçülür. Grafikler ve `best.pt`, `models/runs/detect/` altına; uygulamanın kullandığı ağırlık `models/defect_detector_yolo26n.pt` dosyasına kaydedilir. Eski uygulama ağırlığı ilk yeniden eğitimde `models/archive/` altına yedeklenir.

## Kumaş türü modelini eğitme

    python train_classifier.py

Bu modelin önceki çalışmasında test doğruluğu `%69,5` ölçülmüştü; kusur tespit modelinden ayrı çalışır.

## Uygulamayı çalıştırma

Proje klasöründe:

    python -m streamlit run app.py

Model ağırlığı değiştirildikten sonra uygulamayı yeniden yükleyin veya Streamlit'i yeniden başlatın.
