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

1. Delik / yırtık (iğne izi de bu sınıfa birleştirilir)
2. Leke

Eksik iplik sınıfı bu sürümden çıkarılmıştır. Yalnızca eksik iplik etiketi bulunan eski veri fotoğrafları, yanlışlıkla kusursuz örnek sayılmamaları için yeni eğitim kopyasına alınmaz. Orijinal veri seti olduğu gibi korunur.

Yırtık örnekleri, Roboflow Universe'teki [WNW veri setinin 1. sürümünden](https://universe.roboflow.com/michaels-workspace-nulps/wnw-mu8jd/dataset/1) alınır. Veri seti `CC BY 4.0` lisansını belirtir.

## Kusur veri setini hazırlama

İndirilen `WNW.v1i.yolov11.zip` dosyasını `İndirilenler` klasöründe tutun. Proje klasöründeki VS Code terminalinde:

ZIP içindeki `yolov11` ifadesi veri setinin dışa aktarma biçimini anlatır; model sürümünü belirlemez. Bu projede başlangıç ağırlığı YOLO26n’dir (`models/pretrained/yolo26n.pt`) ve uygulama eğitilmiş kopyayı kullanır.

    python prepare_defect_dataset.py

Betik, özgün veri setlerini değiştirmeden `datasets/fabricguard_v4/` altında yeni bir kopya oluşturur. Eski çokgen etiketlerini YOLO kutularına çevirir; iğne izi, delik ve yırtığı **Delik / yırtık** sınıfında; lekeleri **Leke** sınıfında toplar.

Leke örneklerini artırmak için [FabricSpotDefect veri setinin](https://doi.org/10.17632/6574nhzm8x.1) yalnızca orijinal train/valid/test görüntüleri ve `spot` kutuları eklenir. Böylece artırılmış kopyalar eğitim ve test kümelerine karışmaz. Kaynakta 1.014 orijinal fotoğraf ve 3.288 leke etiketi vardır; indirme yaklaşık 700 MB sürer ve internet bağlantısı gerektirir. Kullanılan veri, CC BY 4.0 lisanslıdır; atıf bilgisi hazırlanan veri klasöründeki `source_metadata/FabricSpotDefect/ATTRIBUTION.txt` dosyasına yazılır.

Başlangıç veri kümesinde 619 eğitim leke kutusu vardı; FabricSpotDefect'ten 2.180 eklenerek `fabricguard_v4` içinde toplam 2.799 eğitim leke kutusu oldu.

Hazırlanan `fabricguard_v4` dağılımı: train 2.908 görüntü (2.860 delik/yırtık, 2.799 leke kutusu), valid 762 görüntü (483, 725), test 613 görüntü (758, 686). Kutular görüntülerdeki nesne örneklerini sayar; bir fotoğrafta birden fazla kusur olabilir.

## Temizlenmiş veri seti (fabricguard_v5)

`fabricguard_v4` denetiminde üç veri sorunu bulundu. `v4` ve özgün kaynaklar değiştirilmeden, bu sorunlu görselleri dışarıda bırakan yeni bir kopya oluşturulur:

    python build_dataset_v5.py

1. **FabricSpotDefect boyut uyuşmazlığı (228 görsel, 762 leke kutusu):** Dosyadaki piksel boyutu (ör. 4032×3024) COCO etiketindeki boyutla (3024×4032) uyuşmuyor. Kutular COCO boyutuna göre ölçeklendiği için bu görsellerde leke kutuları büyük olasılıkla yanlış yerde duruyordu. Doğru dönüş yönü görselden görsele değiştiği için kutular otomatik döndürülmedi; görseller dışarıda bırakıldı.
2. **Etiketsiz eksik iplik (69 görsel):** Özgün veride eksik iplik etiketi de taşıyan görsellerde bu bölgeler v4'te etiketsiz kalmıştı ve modele kusursuz alan gibi gösteriliyordu.
3. **Bölümler arası tekrar (53 görsel):** Aynı orijinal fotoğrafın Roboflow kopyaları farklı bölümlerdeydi (ör. hem train hem test). Fotoğraf test > valid > train önceliğiyle yalnızca bir bölümde tutuldu.

Çıkarılan her görsel nedeniyle birlikte `datasets/fabricguard_v5/excluded_images.csv` dosyasında listelenir.

| Bölüm | Görsel (v4 → v5) | Delik / yırtık kutusu | Leke kutusu | Kusursuz görsel |
|---|---|---|---|---|
| train | 2.908 → 2.622 | 2.589 | 2.140 | 715 |
| valid | 762 → 725 | 470 | 615 | 205 |
| test | 613 → 586 | 737 | 676 | 160 |

Not: Delik / yırtık sınıfındaki kutuların çoğu çok küçük iğne izleridir (train'de yerel kutuların büyük kısmı görüntü alanının %0,1'inden küçük). Bu, sınıfın tutarlı öğrenilmesini zorlaştırabilir; iğne izleri için ayrı karar henüz verilmedi.

Test bölümü yalnızca nihai karşılaştırma için kullanılır; ayar ve veri kararları doğrulama (valid) bölümüne göre verilir. v4 ile ölçülen eski sonuçlar, v5 doğrulama/test bölümleriyle doğrudan karşılaştırılamaz; eski model v5 üzerinde yeniden ölçülmelidir.

## Kusur modelini yerel olarak eğitme

Veri seti hazırlandıktan sonra proje klasöründe:

    python train_defects.py

Eğitim, önceki 3 sınıflı YOLO26n modelinden devralınan ağırlıklarla en fazla 50 tur sürer ve 15 tur boyunca gelişme olmazsa erken durur. Model ayrı test bölümünde ölçülür. Grafikler ve `best.pt`, `models/runs/detect/fabricguard_v4_finetune_yolo26n/` altına; uygulamanın kullandığı ağırlık `models/defect_detector_yolo26n.pt` dosyasına kaydedilir. Eski 3 sınıflı model `models/archive/defect_detector_yolo26n_before_hole_tear_merge.pt` altında saklanır.

### Önceki 3 sınıflı modelin sonucu

- Eğitim 80 tur tamamlandı; en iyi doğrulama sonucu 68. turda alındı.
- Doğrulama: mAP50 `%67,6`, mAP50-95 `%40,7`.
- Ayrı test kümesi: 461 görüntü ve 904 etiketli kusur. Genel mAP50 `%59,9`, mAP50-95 `%33,2`, precision `%62,6`, recall `%59,1`.
- Test mAP50 sınıf bazında: Delik `%35,0`, Leke `%50,3`, Yırtık `%94,5`.
- Bu değerler delik, leke ve yırtığı ayrı sınıflandıran önceki modele aittir. Birleştirilmiş sınıflı modelin test sonuçları eğitim tamamlanınca eklenecek.

mAP değerleri kusur kutularının bulunmasını ve konum doğruluğunu ölçer; sınıflandırma doğruluğuyla aynı şey değildir. Bu testte yırtıklar güçlü, lekeler orta, delikler ise zayıf yakalanıyor. Özellikle delik örneklerinin etiketlerini ve çeşitliliğini iyileştirmek sonraki en yararlı adımdır.

## Kumaş türü modelini eğitme

    python train_classifier.py

Bu modelin önceki çalışmasında test doğruluğu `%69,5` ölçülmüştü; kusur tespit modelinden ayrı çalışır.

## Uygulamayı çalıştırma

Proje klasöründe:

    python -m streamlit run app.py

Model ağırlığı değiştirildikten sonra uygulamayı yeniden yükleyin veya Streamlit'i yeniden başlatın.
