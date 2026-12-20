# FabricGuard AI: YOLO ile Leke Tespiti ve Piksel Tabanlı Leke Silme

FabricGuard AI bir kumaş ya da kıyafet fotoğrafındaki **lekeyi bulur ve siler**:

1. **YOLO** lekeyi kutuyla bulur.
2. **Piksel tabanlı görüntü işleme** lekenin gerçek şeklini çıkarır (LAB renk farkı, Otsu eşikleme, morfolojik açma/kapama).
3. Leke **silinir**: aynı kumaşın temiz bir yerinden doku kopyalanır, uygun yer yoksa OpenCV Telea onarımı kullanılır.
4. **YOLO** onarılmış fotoğrafa tekrar bakar ve lekenin gidip gitmediğini doğrular.

YOLO'nun bulduğu 100 doğrulama fotoğrafında, otomatik yöntemle silmeden sonra YOLO 77 fotoğrafta aynı yerde leke görmedi.
**El Silgisi** demosunda ise leke kamerada iki parmakla silinir (YOLO + el modeli + piksel işleme).

Uygulama açılınca **Leke Silme** sayfası gelir. Önceki sürümün kusur tespiti (delik/yırtık, leke, kumaş türü, renk) menüdeki **Kusur Tespiti** sayfasında durur.

## Kullanım senaryosu

İkinci el kıyafet satışında alıcı ile satıcı arasındaki anlaşmazlıkların önemli bir kısmı ilanda belirtilmeyen kusurlardan doğar. FabricGuard AI, satıcının ilan öncesinde gözden kaçırdığı delik, yırtık ve lekeleri **hatırlatan bir yardımcıdır**: kusurları fotoğrafta işaretler, kumaş türü ve renk gibi ilan bilgilerini önerir ve indirilebilir bir durum raporu üretir. Kesin karar vermez; işaretlenen yerlerin gözle kontrol edilmesi gerekir.

## Kusur Tespiti sayfasının özellikleri

- Dosya yükleme veya kamerayla çekim; birden çok fotoğrafı birlikte inceleme ve özet tablo (CSV).
- Kusur sonucu, kusur türü başına sayı ve yaklaşık kapladığı alan, kusur tablosu (tür, model skoru, konum).
- Kumaş türü tahmini (ilk 3 olasılık) ve baskın renk.
- İşaretli fotoğrafı ve metin raporunu indirme.
- Her kusur türü için ayrı güven eşiği; varsayılanlar doğrulama verisinde ölçülerek seçildi.
- Telefon fotoğraflarının yönü (EXIF) düzeltilir.
- Sol menüde "Model başarısı" ve "Sınırlamalar" açıklamaları.

## El Silgisi (bilgisayarda, kamerayla)

İki modeli birleştiren etkileşimli demo. Streamlit sitesinde değil, kameralı bir bilgisayarda çalışır:

1. **YOLO** (bizim leke modeli) lekeyi bulur.
2. **Piksel tabanlı işleme** lekenin maskesini (LAB renk farkı + Otsu + morfoloji) ve lekesiz halini hazırlar.
3. **El modeli** (MediaPipe Hands, 21 eklem noktası) parmakları izler:
   sadece işaret parmağı açık → imleç, işaret + orta parmak açık → silgi.
4. Silginin geçtiği yerde maskenin içi lekesiz görüntüyle değiştirilir; leke bitince YOLO yeniden kontrol eder.

Windows'ta `EL_SILGI.bat` ile açılır (ilk açılışta MediaPipe ayrı bir `.venv_el` ortamına kurulur).
Tuşlar: BOŞLUK kameradan fotoğraf, F örnek fotoğraf, C YOLO kontrolü, R sıfırla, +/- silgi boyutu, S kaydet, Q çıkış.
MediaPipe yoksa yedek olarak poz YOLO'su (`models/yolo26n-pose.pt`) + ten rengiyle parmak ucu kullanılır.

## Kusur modelinin başarısı

Ölçüm, `fabricguard_v8` **test** bölümünde yapıldı (940 fotoğraf). Test bölümü yalnızca bu son ölçümde kullanıldı; eşik ve model seçimi doğrulama bölümüne göre yapıldı.

**Kullanıcının gözünden** (`evaluate_consistency.py`, varsayılan eşikler: delik / yırtık 0,20, leke 0,15):

| | Delik / yırtık | Leke | Herhangi kusur | Önceki model (herhangi kusur) |
|---|---|---|---|---|
| Kusurlu fotoğrafta uyarı verme | %87,4 | %68,5 | **%81,5** | %62,7 |
| Kusursuz fotoğrafta yanlış alarm | %6,3 | %2,8 | %4,0 | %5,1 |
| Fotoğraf çevrilince, aydınlatılınca veya küçültülünce kararın aynı kalması | %93,4 | %93,6 | %90,7 | %87,6 |

**Kutu doğruluğu** (`evaluate_defects.py`, mAP50):

| Model | Genel | Delik / yırtık | Leke |
|---|---|---|---|
| Önceki model (v4 verisi, 640 piksel) | %28,9 | %48,4 | %9,4 |
| **Yeni model (v8 verisi, 960 piksel)** | **%36,8** | **%56,5** | **%17,2** |

mAP50, kutunun doğru yerde ve doğru boyutta çizilip çizilmediğini ölçer; "fotoğrafta kusur var mı" sorusundan daha katıdır. Leke kutularının yeri hâlâ az isabetlidir; uygulama işaretlenen lekelerin gözle doğrulanmasını ister.

Eski raporlardaki daha yüksek değerler (ör. yırtık için test mAP50 %94,5) bu tabloyla karşılaştırılamaz: o ölçümlerde aynı fotoğrafın parçaları hem eğitimde hem testte bulunuyordu (aşağıya bakın).

Bütün ölçümler `models/evaluations.csv` ve `models/consistency.csv` dosyalarında, ağırlık dosyasının özetiyle birlikte kayıtlıdır.

## Modeller

- `models/defect_detector_yolo26n.pt`: Uygulamanın kullandığı kusur modeli (YOLO26n, `fabricguard_v8`, 960 piksel, 40 tur).
- `models/fabric_classifier.pth`: Kumaş türü sınıflandırıcısı (ResNet18). Önceki çalışmada test doğruluğu `%69,5` ölçülmüştü.
- `models/archive/`: Değiştirilen eski modellerin yedekleri (`defect_detector_yolo26n_before_v8.pt` bir önceki uygulama modelidir).
- `models/runs/detect/`: Eğitim ve ölçüm kayıtları, grafikler.

## Veri setleri ve veri denetimi

Bütün veri sürümleri özgün kaynaklar değiştirilmeden yeni klasörlere kurulur. Her sürümde çıkarılan görseller nedeniyle birlikte `excluded_images.csv` dosyasına yazılır.

| Sürüm | Betik | Ne değişti |
|---|---|---|
| v4 | `prepare_defect_dataset.py` | Yerel veri + WNW yırtıkları + FabricSpotDefect lekeleri, 2 sınıf |
| v5 | `build_dataset_v5.py` | Kaymış etiketler, etiketsiz eksik iplik ve bölümler arası tekrarlar çıkarıldı |
| v6 | `build_dataset_v6.py` | İğne izi içeren görseller çıkarıldı (iğne izleri proje kapsamı dışında) |
| v7 | `build_dataset_v7.py` | Roboflow "fabric defects model" verisi eklendi, gruplu bölme |
| **v8** | `build_dataset_v8.py` | Gerçek kıyafet fotoğraflarından oluşan Defect-Clothes verisi eklendi |

### Denetimde bulunan sorunlar

1. **FabricSpotDefect boyut uyuşmazlığı (228 görsel):** Dosyadaki piksel boyutu COCO etiketindeki boyutla uyuşmuyordu (ör. 4032×3024 ile 3024×4032); leke kutuları yanlış yerde duruyordu. Görseller çıkarıldı.
2. **Etiketsiz eksik iplik (69 görsel):** Eksik iplik sınıfı kaldırıldığında bu bölgeler modele kusursuz alan gibi gösteriliyordu. Görseller çıkarıldı.
3. **İğne izleri (526 görsel):** Delik / yırtık kutularının yaklaşık üçte ikisi çok küçük iğne izleriydi. Kapsam dışı bırakıldı; yalnızca etiketi silmek onları kusursuz alan gibi göstereceği için görseller tümüyle çıkarıldı.
4. **Yırtık verisinin çeşitsizliği ve sızıntı:** WNW'deki yaklaşık 750 yırtık görseli yalnızca 35 fotoğrafın parçalarıydı (hep aynı koyu kumaş, arkasında beyaz zemin). Model gerçek yırtığı değil bu görünümü ezberliyordu; doğrulama ve testteki parçaların kaynak fotoğrafları da eğitimde bulunuyordu. Bu yüzden eski yırtık sonuçları gerçekte olduğundan yüksek görünüyordu.
5. **Art arda çekilmiş kareler:** Roboflow "fabric defects model" verisinde aynı çekimin art arda kareleri eğitim, doğrulama ve teste dağıtılmıştı.

### Gruplu bölme (v7 ve v8)

Aynı kaynak fotoğraftan kesilen parçalar, Roboflow kopyaları ve birbirine çok benzeyen görseller (48×48 gri tonda korelasyon ≥ 0,97) **tek grup** sayılır ve her grup tek bölümde tutulur. Grup listesi `datasets/fabricguard_v8/groups.csv` dosyasındadır. Böylece model eğitimde gördüğü bir fotoğrafın kopyasıyla ölçülmez.

### Eklenen veri setleri (CC BY 4.0)

- [WNW](https://universe.roboflow.com/michaels-workspace-nulps/wnw-mu8jd/dataset/1): yırtık örnekleri.
- [FabricSpotDefect](https://doi.org/10.17632/6574nhzm8x.1): leke örnekleri (yalnızca orijinal görseller).
- [fabric defects model v5](https://universe.roboflow.com/fabricdefects-okk0f/fabric-defects-model): kumaşta delik ve leke. "hole" → delik / yırtık, "stain" → leke; "defect free" kutusu atılır; anlamı belirsiz "vertical" sınıfını taşıyan 118 görsel çıkarılır.
- [Defect-Clothes v3](https://universe.roboflow.com/hawadz/defect-clothes-ukrks): gerçek kıyafet fotoğrafları. "hole" ve "cut" → delik / yırtık, "stain" → leke; kıyafetin tamamını çeviren "clothes" kutusu atılır.

Not: Roboflow'daki "torn" veri seti incelendi ancak kumaş değil yırtık duvar kâğıdı fotoğraflarından oluştuğu için kullanılmadı.

`fabricguard_v8` dağılımı:

| Bölüm | Görsel | Delik / yırtık kutusu | Leke kutusu | Kusursuz görsel |
|---|---|---|---|---|
| train | 4.143 | 2.493 | 4.157 | 1.686 |
| valid | 1.233 | 697 | 1.226 | 495 |
| test | 940 | 539 | 1.081 | 276 |

Veri klasörleri büyük olduğu için GitHub'a gönderilmez (`.gitignore`). Kaynak zipler `datasets/sources/` altına açılır.

## Eğitim ve ölçüm

    python build_dataset_v8.py
    python train_defects.py

`train_defects.py` test bölümünü kullanmaz ve uygulamanın modelini değiştirmez. Ayarlar: 960 piksel, 40 tur, batch 8, görüntüler diskte önbelleğe alınır (yaklaşık 10–15 GB). RTX 3060 Laptop GPU'da yaklaşık 2,2 saat sürdü.

Doğrulama bölümünde ölçmek için:

    python evaluate_defects.py --weights <ağırlık> --data datasets/fabricguard_v8/data.yaml --split valid --label <ad> --imgsz 960
    python evaluate_consistency.py --weights <ağırlık> --data datasets/fabricguard_v8/data.yaml --split valid --label <ad> --imgsz 960 --conf 0.2 --stain-conf 0.1 0.15 0.2

Ayar kararları her zaman `--split valid` ile verilir; `--split test` yalnızca nihai ölçüm içindir.

Denenip uygulamaya alınmayan yöntem: **parçalı tarama** (`fabricguard_inference.py`, fotoğrafı parçalara bölüp ayrı tarama). Doğrulamada kusurlu fotoğraflarda uyarı oranını %77,5'ten %86,4'e çıkardı ama yanlış alarmı %2,4'ten %12,9'a yükseltti; eşiği düşürmekten daha kötü bir denge verdiği için kullanılmadı.

## Uygulamayı çalıştırma

Proje klasöründe:

    python -m streamlit run app.py

veya VS Code'daki Run düğmesi / `python app.py` (dosya kendini Streamlit ile yeniden başlatır). Uygulama internet bağlantısı olmadan da çalışır.
