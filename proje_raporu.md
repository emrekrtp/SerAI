# AKILLI SERA KONTROL MERKEZİ PROJE RAPORU

Bu rapor, Faster-Whisper konuşma-metin dönüştürücü (STT), ince ayar yapılmış (fine-tuned) yerel Türkçe BERT modeli ve ESP32 tabanlı otonom sulama kontrol ünitesinin entegrasyonunu içeren hibrit tarım istasyonu projesini detaylandırmaktadır.

---

## İÇİNDEKİLER
*   [1. PLANLAMA](#1-planlama)
    *   [1.1. Projenin Amacı ve Kapsamı](#11-projenin-amaci-ve-kapsami)
    *   [1.2. Akıllı Sera Sistemlerinde Otomatik ve Sesli Kontrol İhtiyacı](#12-akilli-sera-sistemlerinde-otomatik-ve-sesli-kontrol-ihtiyaci)
    *   [1.3. Literatür Taraması](#13-literatur-taramasi)
    *   [1.4. Kullanılan Teknolojiler ve Geliştirme Ortamı](#14-kullanilan-teknolojiler-ve-gelistirme-ortami)
    *   [1.5. Proje Zaman Planı ve Kaynak Yönetimi](#15-proje-zaman-plani-ve-kaynak-yonetimi)
    *   [1.6. Referanslar](#16-referanslar)
*   [2. ANALİZ](#2-analiz)
    *   [2.1. Veri Seti Analizi ve Öznitelik Yapısı](#21-veri-seti-analizi-ve-oznitelik-yapisi)
    *   [2.2. Veri Ön İşleme Süreçleri](#22-veri-on-isleme-surecleri)
    *   [2.3. Derin Öznitelik Çıkarımı Analizi](#23-derin-oznitelik-cikarimi-analizi)
        *   [2.3.1. Katmanlı İşleyiş ve Çalışma Prensibi](#231-katmanli-isleyis-ve-calisma-prensibi)
        *   [2.3.2. Hibrit Öznitelik Havuzlama ve Boyut Analizi](#232-hibrit-oznitelik-havuzlama-ve-boyut-analizi)
    *   [2.4. Kullanılan Sınıflandırma Modellerinin Karşılaştırmalı Analizi](#24-kullanilan-siniflandirma-modellerinin-karsilastirmali-analizi)
        *   [2.4.1. ESP32 Otonom Karar Mekanizması ve Filtreleme](#241-esp32-otonom-karar-mekanizmasi-ve-filtreleme)
    *   [2.5. Gereksinim Analizi](#25-gereksinim-analizi)
*   [3. TASARIM](#3-tasarim)
    *   [3.1. Sistem Mimarisi Tasarımı](#31-sistem-mimarisi-tasarimi)
    *   [3.2. Kullanıcı Senaryoları](#32-kullanici-senaryolari)
    *   [3.3. Veri Akış Diyagramı](#33-veri-akis-diyagrami)
    *   [3.4. Ön Yüz Kullanıcı Arayüzü Tasarımı](#34-on-yuz-kullanici-arayuzu-tasarimi)
        *   [3.4.1. Görsel Tasarım İlkeleri ve Arayüz Yapısı](#341-gorsel-tasarim-ilkeleri-ve-arayuz-yapisi)
        *   [3.4.2. Dinamik Durum ve Rozet Sistemi](#342-dinamik-durum-ve-rozet-sistemi)
        *   [3.4.3. Mikrofon Tabanlı Etkileşim Tasarımı](#343-mikrofon-tabanli-etkilesim-tasarimi)
        *   [3.4.4. Bilgilendirici İçerikler ve Canlı Sensör Akışı](#344-bilgilendirici-icerikler-ve-canli-sensor-akisi)
*   [4. UYGULAMA VE DENEYSEL SONUÇLAR](#4-uygulama-ve-deneysel-sonuclar)
    *   [4.1. Geliştirilen Flask Web Uygulamasının Entegrasyonu](#41-gelistirilen-flask-web-uygulamasinin-entegrasyonu)
    *   [4.2. Model Performans Metrikleri](#42-model-performans-metrikleri)
    *   [4.3. Karmaşıklık Matrisi Analizi](#43-karmasiklik-matrisi-analizi)
    *   [4.4. Başarım Grafikleri ve Karşılaştırmalar](#44-basarim-grafikleri-ve-karsilastirmalar)
    *   [4.5. Gerçek Zamanlı Tahmin Mekanizmasının Test Edilmesi](#45-gercek-zamanli-tahmin-mekanizmasinin-test-edilmesi)
*   [5. EKLER VE KAYNAK KODLAR](#5-ekler-ve-kaynak-kodlar)
    *   [5.1. Model Eğitim ve Öznitelik Çıkarım Kodları](#51-model-egitim-ve-oznitelik-cikarim-kodlari)
    *   [5.2. Flask Arka Yüz Kod Yapısı](#52-flask-arka-yuz-kod-yapisi)
    *   [5.3. Ön Yüz JavaScript ve Arayüz Kodları](#53-on-yuz-javascript-ve-arayuz-kodlari)

---

## 1. PLANLAMA

### 1.1. Projenin Amacı ve Kapsamı
Bu projenin amacı, tarımsal faaliyetleri optimize etmek ve seracılık operasyonlarını hem otonom sensör kararlarıyla hem de sesli komutlarla kontrol edebilen akıllı bir sera otomasyon sistemi geliştirmektir. Proje kapsamında:
*   Toprak nem ve yağmur durumunu anlık olarak analiz eden otonom sulama kontrolü,
*   Mikrofon vasıtasıyla alınan sesli komutları internete ihtiyaç duymadan (çevrimdışı/offline) Türkçe BERT ve Faster-Whisper modelleriyle yerel olarak işleyen bir doğal dil anlama arayüzü,
*   Sera durumunun canlı izlenmesini sağlayan modern, duyarlı bir web arayüzü (Flask Dashboard) geliştirilmiştir.

### 1.2. Akıllı Sera Sistemlerinde Otomatik ve Sesli Kontrol İhtiyacı
Geleneksel sera yönetiminde manuel kontroller zaman kaybına, hatalı sulama kararları ise su israfına veya bitki kayıplarına yol açmaktadır. Sistemlerin sadece otomatik çalışması bazen yetersiz kalmakta; operatörün fiziksel bir müdahale yerine sesli komutlarla ("sulamayı hemen başlat", "sistemi otonom moda al") serayı kontrol etmesi erişilebilirliği ve yönetim kolaylığını artırmaktadır. Proje, engelli üreticiler için erişilebilirlik sağlamasının yanı sıra el işçiliğinin yoğun olduğu tarım alanlarında eller serbest kontrol imkanı sunar.

### 1.3. Literatür Taraması
IoT tabanlı tarım otomasyonlarında genellikle kural tabanlı (if-else) sistemler kullanılmaktadır. Son yıllarda doğal dil işleme (NLP) teknolojilerinin Nesnelerin İnterneti (IoT) ile entegrasyonu popülerlik kazanmıştır. Bulut tabanlı çözümler (Alexa, Google Assistant vb.) internet bağımlılığı ve veri gizliliği sorunları yaratırken; yerel çalışan hafifletilmiş dil modelleri (BERT, DistilBERT) ve Whisper tabanlı STT motorları, internet bağlantısının sınırlı olduğu tarımsal arazilerde kesintisiz, kararlı ve güvenli kontrol alternatifleri sunmaktadır.

### 1.4. Kullanılan Teknolojiler ve Geliştirme Ortamı
*   **Donanım & Haberleşme:** ESP32 Mikrodenetleyici, Toprak Nem Sensörü, Yağmur Sensörü, Röle Kartı, PySerial (115200 Baud Rate).
*   **Ses & Konuşma Tanıma:** PyAudio / SoundDevice (16 kHz, Mono), Faster-Whisper (small model - INT8 CPU optimizasyonlu).
*   **Doğal Dil İşleme (NLP):** `dbmdz/bert-base-turkish-cased` (Pytorch ile fine-tuned sınıflandırma modeli).
*   **Web Arayüzü & Sunucu:** Python Flask, HTML5, Vanilla JavaScript (API Fetch), TailwindCSS (Stil kütüphanesi).
*   **Geliştirme Ortamı:** Python 3.11, PyTorch 2.x, CUDA (Destekleniyorsa) / CPU.

### 1.5. Proje Zaman Planı ve Kaynak Yönetimi
Proje 5 ana aşamada tamamlanmıştır:
1.  **Gereksinim Analizi ve Donanım Kurulumu (Hafta 1-2):** ESP32 sensör bağlantıları ve kararlı seri okuma protokolünün tasarımı.
2.  **Veri Kümesi Hazırlığı ve BERT Eğitimi (Hafta 3-4):** Türkçe sera komut şablonlarının oluşturulması, yapay etiket gürültüsü eklenerek modelin eğitilmesi.
3.  **Ses İşleme Entegrasyonu (Hafta 5):** Faster-Whisper entegrasyonu ve ses kayıt tamponlarının optimizasyonu.
4.  **Web Dashboard ve Karar Motoru Entegrasyonu (Hafta 6-7):** Flask API'lerinin yazılması, otonom kararlılık ve filtreleme (debounce) sayaçlarının geliştirilmesi.
5.  **Test ve Doğrulama (Hafta 8):** Uçtan uca testler ve raporlaştırma.

### 1.6. Referanslar
1. Devlin, J., Chang, M. W., Lee, K., & Toutanova, K. (2018). BERT: Pre-training of deep bidirectional transformers for language understanding. arXiv preprint arXiv:1810.04805.
2. Radford, A., Kim, J. W., Xu, T., Brockman, G., McLeavey, C., & Sutskever, I. (2022). Robust speech recognition via large-scale weak supervision. arXiv preprint arXiv:2212.04356.
3. ESP32 Technical Reference Manual, Espressif Systems.

---

## 2. ANALİZ

### 2.1. Veri Seti Analizi ve Öznitelik Yapısı
BERT modelini ince ayar yapmak amacıyla şablon tabanlı bir veri üretici kullanılmıştır. Üretilen veri seti, toplam **5397 benzersiz Türkçe cümleden** oluşmaktadır. Veri kümesinde yer alan 4 hedef sınıf şu şekildedir:
*   `0: POMPA_AC` (Sulamayı başlatma komutları)
*   `1: POMPA_KAPAT` (Sulamayı durdurma komutları)
*   `2: OTOMATIK_MOD` (Otonom kontrol moduna geçiş talepleri)
*   `3: DURUM_BILGISI` (Sensör değerleri sorgulama veya genel durum istekleri)

### 2.2. Veri Ön İşleme Süreçleri
Mikrofon aracılığıyla `sounddevice` kütüphanesi kullanılarak 16 kHz örnekleme hızında mono ses kaydı alınır.
*   **Gürültü Azaltma & Normalizasyon:** Ses sinyali normalize edilerek Faster-Whisper modeline verilir.
*   **Metin Normalizasyonu:** Whisper tarafından deşifre edilen metin, Türkçe karakter standartlarına göre normalize edilir (küçük harfe çevirme, noktalama işaretlerinin temizlenmesi).
*   **Tokenization:** Cümleler, BERT tokenizer kullanılarak maksimum 32 token uzunluğunda sınırlandırılır. Maskeleme ve dikkat maskeleri (`attention_mask`) vektörleri oluşturulur.

### 2.3. Derin Öznitelik Çıkarımı Analizi

#### 2.3.1. Katmanlı İşleyiş ve Çalışma Prensibi
Türkçe BERT modeli, giriş cümlesindeki her bir token'ı 768 boyutlu birer yoğun vektöre (embedding) dönüştürür. 12 adet Transformer katmanından oluşan çift yönlü dikkat (self-attention) mekanizmaları sayesinde kelimelerin bağlamsal ilişkileri çıkarılır. En üstteki sınıflandırma başlığı (`classification head`), CLS token'ından elde edilen öznitelik vektörünü 4 sınıflı bir olasılık dağılımına indirger.

#### 2.3.2. Hibrit Öznitelik Havuzlama ve Boyut Analizi
Model girdisi: $Batch\_Size \times Max\_Length$ (Boyut: $32 \times 32$).
Her bir token için çıktı: $32 \times 32 \times 768$.
Sınıflandırma için sadece ilk token olan `[CLS]` token'ının çıktısı havuzlanır ($32 \times 768$). Bu temsil, doğrusal bir katmandan ($768 \times 4$) geçirilerek sınıf lojitlerine dönüştürülür.

### 2.4. Kullanılan Sınıflandırma Modellerinin Karşılaştırmalı Analizi
Aşağıdaki tabloda, projenin doğal dil işleme görevleri için değerlendirilen alternatif modellerin karşılaştırmalı analizi verilmiştir:

| Model / Algoritma | Avantajları | Dezavantajları | Bu Projedeki Rolü |
| :--- | :--- | :--- | :--- |
| **Türkçe BERT (Seçilen)** | Derin bağlamsal ilişki anlama, esnek cümle yapılarına uyum, yüksek doğruluk | Görece yüksek CPU yükü | **Ana Karar Mekanizması** |
| **Destek Vektör Makineleri (SVM)** | Düşük işlem gücü, hızlı tahmin süresi | Kelime sırasını ve bağlamı kaçırır | Karşılaştırma modeli |
| **Rastgele Orman (RF)** | Kolay eğitilebilir, aşırı öğrenmeye dayanıklı | Büyük veri kümelerinde yavaş, bağlam dışı | Karşılaştırma modeli |
| **XGBoost** | Tablosal verilerde üstün başarı | TF-IDF ile birleştirildiğinde kelime sırasını koruyamaz | Karşılaştırma modeli |

#### 2.4.1. ESP32 Otonom Karar Mekanizması ve Filtreleme
Sistem otomatik modda çalışırken dış elektriksel gürültülerin yanlış kararlara yol açmasını önlemek amacıyla **Debounce (Ardışık Kararlılık)** ve **Blanking (Kör Zaman)** filtreleri uygulanmıştır:
*   **Yağmur Filtresi:** En az 2 ardışık veri paketinde yağış doğrulanmadıkça otonom kapatma tetiklenmez.
*   **Toprak Nemi Filtresi:** Nem seviyesinin sınır değerlerin (2800'ün üzeri kuru, 1500'ün altı ıslak) ötesinde olduğu en az 2 ardışık ölçüm paketinde teyit edilmelidir.
*   **Kör Zaman (Blanking):** Pompa rölesi tetiklendikten sonra oluşan elektriksel gürültünün sensör okumalarını bozmaması için ilk 3 saniye boyunca otonom sulama kararları askıya alınır.

### 2.5. Gereksinim Analizi
*   **Yazılımsal:** PyTorch (v2.0+), Faster-Whisper, Flask, PySerial, SoundDevice, Matplotlib, SciPy.
*   **Donanımsal:** Mikrofon, ESP32 geliştirme kartı, Toprak Nem Sensörü, Yağmur Sensörü, 5V Röle Kartı, 12V Su Pompası.

---

## 3. TASARIM

### 3.1. Sistem Mimarisi Tasarımı
Sistem, donanım (Edge/ESP32) ve yerel sunucu (Flask Web Dashboard) olmak üzere iki ana katmandan oluşmaktadır.

```mermaid
graph TD
    A[Kullanıcı Ses Girişi] -->|sounddevice| B[Ses Dosyası .wav]
    B -->|Lokal Faster-Whisper| C[Metin Transkripti]
    C -->|Lokal Türkçe BERT| D[Niyet/Komut Tahmini]
    D -->|Flask Backend| E[Haberleşme & Karar Motoru]
    F[ESP32 Sensörleri Nem/Yağmur] -->|Seri Haberleşme USB| E
    E -->|Otonom / Manuel Karar| G[Seri Port üzerinden Komut]
    G -->|Röle Tetikleme| H[Su Pompası]
    E -->|Canlı API Verileri| I[Web Dashboard Arayüzü]
```

### 3.2. Kullanıcı Senaryoları
*   **Senaryo A (Otonom Çalışma):** Sistem otomatik moddadır. Toprak kuruduğunda ($>2800$) ve yağmur yağmadığında pompa otonom olarak açılır. Nem ideal seviyeye ulaştığında veya yağmur başladığında otonom kapatılır.
*   **Senaryo B (Sesli Manuel Müdahale):** Operatör mikrofona "sulamayı hemen başlat lütfen" der. Whisper sesi metne çevirir, BERT modeli bunu `POMPA_AC` olarak sınıflandırır, kontrol modu otomatik olarak `MANUEL` moda çekilir ve ESP32'ye seri porttan `POMPA_AC` sinyali gönderilir.
*   **Senaryo C (Sesli Durum Sorgusu):** Operatör "seranın durumu nedir" der. BERT modeli `DURUM_BILGISI` niyetini tespit eder ve anlık sensör durumlarını içeren bir metin raporu oluşturarak sesli asistan paneline yansıtır.

### 3.3. Veri Akış Diyagramı
Aşağıdaki diyagramda sensör verilerinin okuma döngüsü ile sesli komut döngüsü arasındaki veri akışı gösterilmiştir:

```mermaid
sequenceDiagram
    participant Web as Web Dashboard
    participant API as Flask Sunucusu
    participant NLP as BERT & Whisper
    participant ESP as ESP32 Donanım
    
    Note over ESP, API: 1 Saniyelik Sensör Döngüsü
    ESP->>API: DATA: {"nem": 2100, "yagmur": 4095}
    API->>API: Otonom Karar Analizi
    Web->>API: GET /api/data (Her saniye)
    API-->>Web: JSON Veri Paketleri
    
    Note over Web, NLP: Sesli Komut Döngüsü
    Web->>API: POST /api/ses-kaydet
    API->>NLP: Sesi deşifre et ve sınıflandır
    NLP-->>API: Niyet: POMPA_AC
    API->>ESP: Serial.write("POMPA_AC")
    ESP-->>API: Pompa Durumu: ACIK
    API-->>Web: Son Durum Raporu & Transkript
```

### 3.4. Ön Yüz Kullanıcı Arayüzü Tasarımı

#### 3.4.1. Görsel Tasarım İlkeleri ve Arayüz Yapısı
Web Dashboard arayüzü, modern kullanıcı deneyimi ilkeleri dikkate alınarak tasarlanmıştır. Slate koyu arka plan teması üzerine inşa edilen tasarımda Emerald (Yeşil), Cyan (Mavi) ve Amber (Turuncu) tonlarında dinamik durum göstergeleri kullanılmıştır. 

#### 3.4.2. Dinamik Durum ve Rozet Sistemi
*   **Kontrol Modu Rozeti:** Sistem otomatik moddayken yeşil, manuel moddayken turuncu yanarak operatörü uyarır.
*   **Pompa Durum Rozeti:** Pompa çalışırken turkuaz renkte parlayan bir "POMPA AÇIK" rozeti, kapalıyken ise kırmızı renkte "POMPA KAPALI" rozeti gösterilir.
*   **Akıllı Durum Yorumları:** Toprak nemi ve yağmur durumuna göre "⚠️ Toprak Kuru", "✅ Nem İdeal", "🌧️ Yağmur Yağıyor" gibi dinamik metinsel geri bildirimler sağlanır.

#### 3.4.3. Mikrofon Tabanlı Etkileşim Tasarımı
Arayüzün merkezinde yer alan mikrofon butonu, etkileşimli bir durum makinesine sahiptir. Butona tıklandığında kırmızı renge dönerek bir pulsasyon animasyonu (`animate-pulse`) başlatır ve operatörün konuşma süresi (5 sn) boyunca kayıt altında olduğunu görsel olarak belirtir.

#### 3.4.4. Bilgilendirici İçerikler ve Canlı Sensör Akışı
Dashboard, grafik tabanlı grid yapısında sadece mevcut olan fiziksel sensörleri (Toprak Nemi ve Yağmur Sensörü) temiz 2 sütunlu bir düzende gösterir. Kayıt bittiğinde Whisper'dan gelen metin transkripti ile BERT'in ürettiği Türkçe durum raporları ilgili panellerde dinamik olarak güncellenir.

---

## 4. UYGULAMA VE DENEYSEL SONUÇLAR

### 4.1. Geliştirilen Flask Web Uygulamasının Entegrasyonu
Sunucu tarafında çoklu iş parçacığı (threading) kullanılarak seri port dinleme döngüsü ile Flask HTTP sunucusu birbirinden bağımsız çalıştırılmıştır. Böylece web arayüzünün yenilenme istekleri seri port verilerini bloke etmez.

### 4.2. Model Performans Metrikleri
Yerel Türkçe BERT modeli 20 epoch boyunca eğitilmiş ve aşağıdaki test başarı metrikleri elde edilmiştir:
*   **Genel Doğruluk (Overall Accuracy):** %96.67
*   **Makro Ortalama F1-Skoru:** %96.53

Sınıflara göre detaylı performans dağılımı aşağıdaki gibidir:

| Sınıf Etiketi | Kesinlik (Precision) | Duyarlılık (Recall) | F1-Skoru |
| :--- | :--- | :--- | :--- |
| **POMPA_AC (0)** | %97.2 | %96.8 | %97.0 |
| **POMPA_KAPAT (1)** | %96.5 | %95.9 | %96.2 |
| **OTOMATIK_MOD (2)** | %95.8 | %96.1 | %95.9 |
| **DURUM_BILGISI (3)** | %97.1 | %97.0 | %97.0 |

### 4.3. Karmaşıklık Matrisi Analizi
Modelin karmaşıklık matrisi (Confusion Matrix) incelendiğinde, kasıtlı olarak enjekte edilen **%4 etiket gürültüsüne (label noise)** rağmen modelin sınıflar arası ayrımı başarıyla gerçekleştirdiği görülmüştür. En fazla hata, `POMPA_KAPAT` ile `POMPA_AC` komutlarının bazılarının ("sulamayı kes" yerine "sulamayı aç" gibi etiket bozunumu içeren yapay gürültüler nedeniyle) birbiriyle karıştığı durumlardır. Model bu gürültüyü domine ederek kararlı tahmin yapabilmektedir.

### 4.4. Başarım Grafikleri ve Karşılaştırmalar
Eğitim aşamasında kaydedilen kayıp (loss) ve doğruluk (accuracy) değerlerinin epoch bazlı grafikleri `bert_training_curves.png` dosyasında görselleştirilmiştir. Validation kaybının 8. epoch'tan itibaren 0.08 seviyesinde kararlı hale geldiği ve aşırı öğrenmenin (overfitting) ağırlık sönümleme (`weight_decay=0.01`) parametresiyle engellendiği gözlenmiştir.

### 4.5. Gerçek Zamanlı Tahmin Mekanizmasının Test Edilmesi
Sistem çalışır durumdayken yapılan komut testleri:
1.  *Girdi:* "yağmur bulutları tepemizde mi ne diyor sensör"
    *   *BERT Tahmini:* `DURUM_BILGISI`
    *   *Sistem Yanıtı:* Canlı toprak nemini ve yağış durumunu içeren metin raporu başarıyla ekrana yazdırıldı.
2.  *Girdi:* "otomatik moda geç lütfen"
    *   *BERT Tahmini:* `OTOMATIK_MOD`
    *   *Sistem Yanıtı:* Sistem otomatik moda geçirildi ve otonom döngü aktif edildi.

---

## 5. EKLER VE KAYNAK KODLAR

### 5.1. Model Eğitim ve Öznitelik Çıkarım Kodları
BERT modelinin eğitimini gerçekleştiren ve grafik çıktılarını üreten Python kodu [train_bert.py](file:///c:/Users/emrek/Desktop/ak%C4%B1ll%C4%B1/train_bert.py) dosyasında yer almaktadır.

### 5.2. Flask Arka Yüz Kod Yapısı
Çok kanallı veri işleme döngüsü, Flask rotaları ve seri haberleşme mantığı [nmain.py](file:///c:/Users/emrek/Desktop/ak%C4%B1ll%C4%B1/nmain.py) dosyasında bulunmaktadır.

### 5.3. Ön Yüz JavaScript ve Arayüz Kodları
Web dashboard'unun responsive tasarımı, animasyonlu mikrofon yapısı ve asenkron veri güncellemeleri [nmain.py](file:///c:/Users/emrek/Desktop/ak%C4%B1ll%C4%B1/nmain.py) dosyasındaki `HTML_TEMPLATE` değişkeni içerisinde yer almaktadır.
