# 🌿 Akıllı Sera Kontrol Merkezi — SerAI

> Türkçe BERT & Faster-Whisper ile yerel sesli komut ve otonom sulama otomasyonu

[![Python](https://img.shields.io/badge/Python-3.11-blue?logo=python)](https://python.org)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-red?logo=pytorch)](https://pytorch.org)
[![Flask](https://img.shields.io/badge/Flask-Web%20Dashboard-black?logo=flask)](https://flask.palletsprojects.com)
[![License](https://img.shields.io/badge/Lisans-MIT-green)](LICENSE)

---

## 📖 Proje Hakkında

Bu proje, tarımsal faaliyetleri optimize etmek amacıyla geliştirilmiş hibrit bir sera otomasyon sistemidir. Sistem:

- **İnternetsiz çalışır** — Whisper ve BERT tamamen yerel (offline) çalışır
- **Sesli komut alır** — "Sulamayı başlat", "Sistemi otonom moda al" gibi Türkçe komutlar
- **Otonom sulama yapar** — Toprak nemi ve yağmur sensörlerine göre kendi kararını verir
- **Web dashboard sunar** — Canlı sensör izleme ve manuel kontrol arayüzü

---

## 🏗️ Sistem Mimarisi

```
Mikrofon (ses kaydı)
    │
    ▼
Faster-Whisper (STT) ──→ Türkçe metin
    │
    ▼
Türkçe BERT (NLU) ──→ POMPA_AC / POMPA_KAPAT / OTOMATIK_MOD / DURUM_BILGISI
    │
    ▼
Flask API ──→ ESP32 (Seri Port) ──→ Röle ──→ Su Pompası
    │
    ▼
Web Dashboard (Tarayıcı)
```

---

## 🛠️ Teknoloji Yığını

### Donanım
| Bileşen | Açıklama |
|---|---|
| ESP32 | Ana mikrodenetleyici |
| Toprak Nem Sensörü | Analog çıkışlı kapasitif sensör |
| Yağmur Sensörü | Analog kapasitif yağış algılayıcı |
| 5V Röle Kartı | Pompa kontrolü için |
| 6V DC Su Pompası | Sulama mekanizması |

### Yazılım
| Kütüphane | Kullanım |
|---|---|
| `faster-whisper` | Konuşma → Metin (INT8 CPU optimizasyonu) |
| `transformers` + `torch` | Türkçe BERT niyet sınıflandırması |
| `pyserial` | ESP32 seri haberleşme (115200 baud) |
| `flask` | Web dashboard ve REST API |
| `sounddevice` + `scipy` | Ses kaydı (16 kHz, mono) |

---

## 🤖 BERT Modeli

Temel model olarak [`dbmdz/bert-base-turkish-cased`](https://huggingface.co/dbmdz/bert-base-turkish-cased) kullanılmış ve sera komutlarına göre ince ayar yapılmıştır.

### Sınıflar
| ID | Sınıf | Örnek Komut |
|---|---|---|
| 0 | `POMPA_AC` | "Sulamayı hemen başlat lütfen" |
| 1 | `POMPA_KAPAT` | "Pompayı durdur" |
| 2 | `OTOMATIK_MOD` | "Sistemi otomatik moda al" |
| 3 | `DURUM_BILGISI` | "Seranın durumu nedir?" |

### Eğitim Sonuçları
| Metrik | Değer |
|---|---|
| Genel Doğruluk | **%96.67** |
| Makro F1-Skoru | **%96.53** |
| Eğitim Verisi | 5.397 Türkçe cümle |
| Epoch | 20 |

---

## ⚙️ Otonom Karar Mekanizması

Sistem otomatik modda çalışırken elektriksel gürültüye karşı iki filtre aktiftir:

### Debounce (Ardışık Kararlılık)
- **Toprak nemi:** `> 2800` = kuru, `< 1500` = ıslak → En az **2 ardışık ölçüm**de teyit gerekir
- **Yağmur:** `< 2500` = yağmur var → En az **2 ardışık ölçüm**de teyit gerekir

### Blanking (Kör Zaman)
- Pompa rölesi tetiklendikten sonra **ilk 3 saniye** otonom kararlar askıya alınır (elektriksel gürültü önleme)

---

## 🚀 Kurulum

### 1. Gereksinimler

```bash
pip install -r requirements.txt
```

### 2. BERT Modelini Eğit

Model ağırlıkları (`model.safetensors`, ~423 MB) boyut nedeniyle repoya dahil edilmemiştir. Modeli kendin eğitebilirsin:

```bash
python train_bert.py
```

Eğitim tamamlandığında `bert_command_model/` klasörü otomatik oluşturulur.

### 3. ESP32 Port Ayarı

`nmain.py` içindeki port ayarını kendi sistemine göre güncelle:

```python
# Linux için genellikle: /dev/ttyUSB0
# Windows için: COM5
SERIAL_PORT = "/dev/ttyUSB0"
```

### 4. Uygulamayı Başlat

```bash
python nmain.py
```

Tarayıcıdan aç: **http://127.0.0.1:5000**

---

## 📁 Proje Yapısı

```
SerAI/
├── nmain.py               # Ana uygulama (Flask + Whisper + BERT + ESP32)
├── train_bert.py          # BERT model eğitim scripti
├── test_bert.py           # Model test scripti
├── command_dataset.json   # Eğitim veri seti (5.397 Türkçe cümle)
├── requirements.txt       # Python bağımlılıkları
├── bert_command_model/    # Eğitilmiş model (model.safetensors hariç)
│   ├── config.json
│   ├── tokenizer_config.json
│   ├── vocab.txt
│   └── special_tokens_map.json
│   # ⚠️ model.safetensors buraya gelecek (train_bert.py çalıştır)
└── sketch_jun1a/          # ESP32 Arduino kodu
```

---

## 📊 Web Dashboard

| Alan | Açıklama |
|---|---|
| Toprak Nem Değeri | Anlık ADC okuması (0-4095) |
| Yağmur Sensörü | Anlık ADC okuması (0-4095) |
| Kontrol Modu | OTOMATİK / MANUEL |
| Pompa Durumu | AÇIK / KAPALI |
| Mikrofon İstasyonu | 5 saniyelik sesli komut kaydı |
| Asistan Raporu | Whisper transkripti + BERT kararı |

---

## 👤 Geliştirici

**Emre Karatop** — 220610006  
İleri Derin Öğrenme Dersi Projesi  
Danışman: Doç. Dr. Yeşim Dokuz
