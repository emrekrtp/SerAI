import os
import json
import time
import threading
import numpy as np
import sounddevice as sd
from scipy.io import wavfile
from faster_whisper import WhisperModel
import serial  # Seri haberleşme için pyserial kütüphanesi
import re
import torch
from transformers import BertTokenizer, BertForSequenceClassification
from flask import Flask, jsonify, request, render_template_string


# --- 1. SİSTEM VE MODEL AYARLARI ---
SERIAL_PORT = "COM5" 
BAUD_RATE = 115200
SAMPLE_RATE = 16000
DURATION = 5  # Ses kayıt süresi (Saniye)
AUDIO_FILE = "input.wav"

# --- 2. GLOBAL DURUM DEĞİŞKENLERİ ---
# Hatalı başlangıç tetiklemelerini önlemek için nem başlangıçta ideal aralık olan 3500 olarak tanımlanır.
son_sensor_verisi = {"nem": 3500, "yagmur": 4095, "temp": 0.0, "hum": 0.0}
pompa_durumu = "KAPALI"      # ACIK / KAPALI
kontrol_modu = "OTOMATIK"    # OTOMATIK / MANUEL
whisper_metni = ""
son_rapor = "Sistem başlatıldı. İstasyon komutlarınızı bekliyor..."
esp32 = None

# Otonom kararlılık için zamanlayıcı ve ardışık doğrulama sayaçları
pompa_son_degisim_zamani = 0  # Pompa durumunun en son değiştiği zaman damgası
nem_kuru_sayac = 0            # Toprağın kararlı şekilde kuru kaldığı süre sayacı
nem_islak_sayac = 0           # Toprağın kararlı şekilde ıslak kaldığı süre sayacı
yagmur_sayac = 0              # Yağmurun kararlı şekilde yağdığı süre sayacı

# --- 3. YAPAY ZEKA MODELLERİ KURULUMU ---

# DLL hatalarını tamamen bertaraf eden ve CPU'da kararlı çalışan "small" model
print("[...] Lokal Whisper 'small' modeli CPU üzerinde yükleniyor (Lütfen bekleyin)...")
whisper_model = WhisperModel("small", device="cpu", compute_type="int8")
print("[✓] Whisper 'small' modeli başarıyla başlatıldı!")

# Yerel İnce Ayarlı Türkçe BERT Modeli Yükleme
BERT_MODEL_PATH = "./bert_command_model"
print("[...] Lokal ince ayarlı Türkçe BERT modeli yükleniyor (Lütfen bekleyin)...")
bert_tokenizer = BertTokenizer.from_pretrained(BERT_MODEL_PATH)
bert_model = BertForSequenceClassification.from_pretrained(BERT_MODEL_PATH)
bert_model.eval()
print("[✓] Lokal Türkçe BERT modeli başarıyla başlatıldı!")

def bert_komut_siniflandir(metin):
    """Whisper'dan gelen metni Türkçe BERT modeliyle sınıflandırır."""
    inputs = bert_tokenizer(metin, return_tensors="pt", padding=True, truncation=True, max_length=32)
    with torch.no_grad():
        outputs = bert_model(**inputs)
        logits = outputs.logits
        pred_class = torch.argmax(logits, dim=1).item()
    
    # 0: POMPA_AC, 1: POMPA_KAPAT, 2: OTOMATIK_MOD, 3: DURUM_BILGISI
    mapping = {
        0: "POMPA_AC",
        1: "POMPA_KAPAT",
        2: "OTOMATIK_MOD",
        3: "DURUM_BILGISI"
    }
    return mapping.get(pred_class, "DURUM_BILGISI")


# --- 4. FLASK WEB UYGULAMASI VE TASARIMI ---
app = Flask(__name__)

HTML_TEMPLATE = """
<!DOCTYPE html>
<html lang="tr">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Akıllı Sera Otomasyon Paneli</title>
    <script src="https://cdn.jsdelivr.net/npm/@tailwindcss/browser@4"></script>
    <style>
        body { background-color: #0f172a; color: #f8fafc; }
    </style>
</head>
<body class="p-6">
    <div class="max-w-5xl mx-auto">
        <header class="flex justify-between items-center border-b border-slate-700 pb-4 mb-6">
            <div>
                <h1 class="text-3xl font-bold text-emerald-400">Akıllı Sera Kontrol Merkezi</h1>
                <p class="text-slate-400 text-sm">Gemini, Whisper & Türkçe BERT Entegreli Hibrit Tarım İstasyonu</p>

            </div>
            <div class="flex gap-3">
                <span id="badge-mod" class="px-4 py-1.5 rounded-full text-xs font-semibold bg-blue-500/20 text-blue-400 border border-blue-500/30">OTOMATIK</span>
                <span id="badge-pompa" class="px-4 py-1.5 rounded-full text-xs font-semibold bg-red-500/20 text-red-400 border border-red-500/30">POMPA KAPALI</span>
            </div>
        </header>

        <!-- SENSÖR PANELİ -->
        <div class="grid grid-cols-1 md:grid-cols-2 gap-6 mb-6">
            <div class="bg-slate-800/50 p-6 rounded-2xl border border-slate-700/60 shadow-xl">
                <h3 class="text-slate-400 text-sm font-medium mb-2">Toprak Nem Değeri</h3>
                <div class="flex items-baseline gap-2">
                    <span id="txt-nem" class="text-4xl font-extrabold text-white">2000</span>
                    <span class="text-slate-500 text-xs">(0-4095)</span>
                </div>
                <p id="desc-nem" class="text-xs text-slate-400 mt-3">Veri bekleniyor...</p>
            </div>

            <div class="bg-slate-800/50 p-6 rounded-2xl border border-slate-700/60 shadow-xl">
                <h3 class="text-slate-400 text-sm font-medium mb-2">Yağmur Sensörü</h3>
                <div class="flex items-baseline gap-2">
                    <span id="txt-yagmur" class="text-4xl font-extrabold text-white">4095</span>
                    <span class="text-slate-500 text-xs">(0-4095)</span>
                </div>
                <p id="desc-yagmur" class="text-xs text-slate-400 mt-3">Veri bekleniyor...</p>
            </div>
        </div>

        <!-- HIZLI KONTROL VE ASİSTAN -->
        <div class="grid grid-cols-1 md:grid-cols-3 gap-6">
            
            <!-- MANUEL KONTROLLER -->
            <div class="bg-slate-800/50 p-6 rounded-2xl border border-slate-700/60 shadow-xl flex flex-col justify-between">
                <div>
                    <h3 class="text-slate-300 font-bold mb-4">Manuel Müdahale</h3>
                    <p class="text-xs text-slate-400 mb-6">Manuel komut gönderildiğinde sistem otomatik olarak 'Manuel Mod'a geçiş yapar.</p>
                </div>
                <div class="grid grid-cols-2 gap-3">
                    <button onclick="gonderKomut('mod', 'MANUEL')" class="bg-amber-600 hover:bg-amber-500 text-white py-2.5 rounded-xl text-xs font-semibold transition cursor-pointer">Manuel Mod</button>
                    <button onclick="gonderKomut('mod', 'OTOMATIK')" class="bg-emerald-600 hover:bg-emerald-500 text-white py-2.5 rounded-xl text-xs font-semibold transition cursor-pointer">Otomatik Mod</button>
                    <button onclick="gonderKomut('pompa', 'AC')" class="bg-slate-700 hover:bg-slate-600 text-white py-2.5 rounded-xl text-xs font-semibold transition col-span-1 cursor-pointer">Pompa Aç</button>
                    <button onclick="gonderKomut('pompa', 'KAPAT')" class="bg-slate-700 hover:bg-slate-600 text-white py-2.5 rounded-xl text-xs font-semibold transition col-span-1 cursor-pointer">Pompa Kapat</button>
                </div>
            </div>

            <!-- SESLİ ASİSTAN SENSÖR BUTONU -->
            <div class="bg-slate-800/50 p-6 rounded-2xl border border-slate-700/60 shadow-xl flex flex-col items-center justify-center text-center">
                <h3 class="text-slate-300 font-semibold mb-4">Mikrofon İstasyonu</h3>
                <button id="btn-mic" onclick="sesliKomutAl()" class="w-24 h-24 rounded-full bg-emerald-500 hover:bg-emerald-400 flex items-center justify-center text-3xl shadow-lg shadow-emerald-500/20 transition-all transform active:scale-95 cursor-pointer">
                    🎤
                </button>
                <p id="mic-durum" class="text-xs text-slate-400 mt-4">Sesli komut vermek için butona tıkla (5 sn)</p>
            </div>

            <!-- ASİSTAN RAPOR EKRANI -->
            <div class="bg-slate-800/50 p-6 rounded-2xl border border-slate-700/60 shadow-xl flex flex-col justify-between">
                <div>
                    <h3 class="text-sm font-semibold text-slate-400 mb-2">Whisper Transkript:</h3>
                    <div id="txt-whisper" class="bg-slate-900/60 p-3 rounded-lg text-sm text-emerald-300 min-h-[40px] italic border border-slate-700/40">
                        Söyledikleriniz burada çözülecektir...
                    </div>
                </div>
                <div class="mt-4">
                    <h3 class="text-sm font-semibold text-slate-400 mb-2">Gemini Yapay Zeka Raporu:</h3>
                    <div id="txt-rapor" class="bg-slate-900/60 p-4 rounded-lg text-sm text-slate-200 min-h-[100px] max-h-[150px] overflow-y-auto border border-slate-700/40 leading-relaxed">
                        Sistem başlatıldı, dinlemede.
                    </div>
                </div>
            </div>

        </div>
    </div>

    <script>
        async function verileriGuncelle() {
            try {
                const response = await fetch('/api/data');
                const data = await response.json();

                // Sensör Verileri Güncelleme
                document.getElementById('txt-nem').innerText = data.nem;
                document.getElementById('txt-yagmur').innerText = data.yagmur;

                // Kontrol Modu Rozeti
                const bMod = document.getElementById('badge-mod');
                bMod.innerText = data.kontrol_modu;
                if(data.kontrol_modu === 'OTOMATIK') {
                    bMod.className = "px-4 py-1.5 rounded-full text-xs font-semibold bg-emerald-500/20 text-emerald-400 border border-emerald-500/30";
                } else {
                    bMod.className = "px-4 py-1.5 rounded-full text-xs font-semibold bg-amber-500/20 text-amber-400 border border-amber-500/30";
                }

                // Pompa Durum Rozeti
                const bPompa = document.getElementById('badge-pompa');
                bPompa.innerText = "POMPA " + data.pompa_durumu;
                if(data.pompa_durumu === 'ACIK') {
                    bPompa.className = "px-4 py-1.5 rounded-full text-xs font-semibold bg-cyan-500/20 text-cyan-400 border border-cyan-500/30";
                } else {
                    bPompa.className = "px-4 py-1.5 rounded-full text-xs font-semibold bg-red-500/20 text-red-400 border border-red-500/30";
                }

                // Akıllı Durum Yorumları
                document.getElementById('desc-nem').innerText = data.nem > 2800 ? "⚠️ Toprak Kuru" : (data.nem > 3500 ? "✅ Nem İdeal" : "💧 Fazla Islak");
                document.getElementById('desc-yagmur').innerText = data.yagmur < 3000 ? "🌧️ Yağmur Yağıyor" : "☀️ Hava Açık";

                // Metinsel Çıktılar
                if(data.whisper_metni) {
                    document.getElementById('txt-whisper').innerText = `"${data.whisper_metni}"`;
                }
                if(data.son_rapor) {
                    document.getElementById('txt-rapor').innerText = data.son_rapor;
                }

            } catch (error) {
                console.error("Sensör verileri güncellenemedi:", error);
            }
        }

        async function gonderKomut(eylem, deger) {
            await fetch('/api/komut', {
                method: 'POST',
                headers: {'Content-Type': 'application/json'},
                body: JSON.stringify({eylem, deger})
            });
            verileriGuncelle();
        }

        async function sesliKomutAl() {
            const btn = document.getElementById('btn-mic');
            const durum = document.getElementById('mic-durum');
            
            btn.disabled = true;
            btn.className = "w-24 h-24 rounded-full bg-red-600 flex items-center justify-center text-3xl shadow-lg shadow-red-500/20 animate-pulse cursor-not-allowed";
            durum.innerText = "⏱️ Dinleniyor... Konuşun!";

            await fetch('/api/ses-kaydet', { method: 'POST' });

            btn.disabled = false;
            btn.className = "w-24 h-24 rounded-full bg-emerald-500 hover:bg-emerald-400 flex items-center justify-center text-3xl shadow-lg shadow-emerald-500/20 transition-all transform active:scale-95 cursor-pointer";
            durum.innerText = "Kayıt bitti, yapay zeka işliyor...";
            
            setTimeout(() => { durum.innerText = "Sesli komut vermek için butona tıkla (5 sn)"; }, 3000);
        }

        // 1 Saniyede bir panel verilerini yenile
        setInterval(verileriGuncelle, 1000);
    </script>
</body>
</html>
"""

# --- 5. ARKA PLAN ESP32 DİNLEME VE OTONOM SULAMA SİSTEMİ (THREAD) ---
def esp32_dinle():
    """ESP32'den gelen verileri okur ve otomatik kontrol modu aktifse kararları verir."""
    global son_sensor_verisi, esp32, pompa_durumu, kontrol_modu
    global pompa_son_degisim_zamani, nem_kuru_sayac, nem_islak_sayac, yagmur_sayac
    
    while True:
        if esp32 and esp32.is_open:
            try:
                if esp32.in_waiting > 0:
                    satir = esp32.readline().decode('utf-8', errors='ignore').strip()
                    if satir.startswith("DATA:"):
                        json_str = satir.replace("DATA:", "").strip()
                        veri = json.loads(json_str)
                        
                        # Canlı gelen verileri anlık olarak güncelle
                        son_sensor_verisi['nem'] = veri.get('nem', 4095)
                        son_sensor_verisi['yagmur'] = veri.get('yagmur', 4095)
                        son_sensor_verisi['temp'] = veri.get('temp', 0.0)
                        son_sensor_verisi['hum'] = veri.get('hum', 0.0)
                        
                        # OTOMATIK (OTONOM) SULAMA MANTIĞI
                        if kontrol_modu == "OTOMATIK":
                            analog_nem = son_sensor_verisi['nem']
                            analog_yagmur = son_sensor_verisi['yagmur']
                            yagmur_yagiyor_mu = analog_yagmur < 3000
                            
                            su_an = time.time()
                            # ELEKTRİKSEL GÜRÜLTÜ BLANKING: Pompa yeni tetiklendiyse ilk 1 saniye kararları askıya al.
                            if su_an - pompa_son_degisim_zamani < 1:
                                nem_kuru_sayac = 0
                                nem_islak_sayac = 0
                                yagmur_sayac = 0
                                continue
                            
                            # YAĞMUR DEBOUNCE: En az 2 ardışık veri paketi boyunca kararlı yağış algılanmalı
                            if yagmur_yagiyor_mu:
                                yagmur_sayac += 1
                            else:
                                yagmur_sayac = 0
                                
                            # TOPRAK NEMİ DEBOUNCE: 2 ardışık veri paketi boyunca kararlı kuru veya ıslak kalmalı
                            if analog_nem > 2800:
                                nem_kuru_sayac += 1
                                nem_islak_sayac = 0
                            elif analog_nem < 3500:
                                nem_islak_sayac += 1
                                nem_kuru_sayac = 0
                            else:
                                nem_kuru_sayac = 0
                                nem_islak_sayac = 0
                            
                            # AKSİYON TETİKLEME KARARLARI
                            # 1. Yağmur başladıysa pompayı kapat
                            if yagmur_sayac >= 1 and pompa_durumu == "ACIK":
                                esp32.write(b"POMPA_KAPAT\n")
                                pompa_durumu = "KAPALI"
                                pompa_son_degisim_zamani = su_an
                                yagmur_sayac = 0
                                nem_kuru_sayac = 0
                                nem_islak_sayac = 0
                                print("\n[OTONOM] Yağış algılandı! Pompa kapatıldı.")
                                
                            # 2. Yağmur yoksa ve toprak kuruysa sulamayı başlat
                            elif not yagmur_yagiyor_mu and nem_kuru_sayac >= 1 and pompa_durumu == "KAPALI":
                                esp32.write(b"POMPA_AC\n")
                                pompa_durumu = "ACIK"
                                pompa_son_degisim_zamani = su_an
                                nem_kuru_sayac = 0
                                print("\n[OTONOM] Toprak kuru! Sulama başlatıldı.")
                                
                            # 3. Toprak neme doyduysa sulamayı kes
                            elif nem_islak_sayac >= 1 and pompa_durumu == "ACIK":
                                esp32.write(b"POMPA_KAPAT\n")
                                pompa_durumu = "KAPALI"
                                pompa_son_degisim_zamani = su_an
                                nem_islak_sayac = 0
                                print("\n[OTONOM] Nem seviyesi doygun! Sulama durduruldu.")
            except Exception as e:
                pass
        time.sleep(0.01)

# --- 6. FLASK WEB ROTACILARI VE API ENDPOINT'LERİ ---

@app.route('/')
def index():
    return render_template_string(HTML_TEMPLATE)

@app.route('/api/data')
def get_data():
    return jsonify({
        "nem": son_sensor_verisi['nem'],
        "yagmur": son_sensor_verisi['yagmur'],
        "temp": son_sensor_verisi['temp'],
        "hum": son_sensor_verisi['hum'],
        "pompa_durumu": pompa_durumu,
        "kontrol_modu": kontrol_modu,
        "whisper_metni": whisper_metni,
        "son_rapor": son_rapor
    })

@app.route('/api/komut', methods=['POST'])
def post_komut():
    global kontrol_modu, pompa_durumu, esp32, pompa_son_degisim_zamani
    global nem_kuru_sayac, nem_islak_sayac, yagmur_sayac
    data = request.json
    eylem = data.get('eylem')
    deger = data.get('deger')

    if eylem == 'mod':
        kontrol_modu = deger
        nem_kuru_sayac = 0
        nem_islak_sayac = 0
        yagmur_sayac = 0
    elif eylem == 'pompa':
        kontrol_modu = "MANUEL"  # Kullanıcı müdahalesi sistemi manuel moda alır
        if deger == 'AC':
            esp32.write(b"POMPA_AC\n")
            pompa_durumu = "ACIK"
            pompa_son_degisim_zamani = time.time()
        elif deger == 'KAPAT':
            esp32.write(b"POMPA_KAPAT\n")
            pompa_durumu = "KAPALI"
            pompa_son_degisim_zamani = time.time()
            
    return jsonify({"status": "success"})

@app.route('/api/ses-kaydet', methods=['POST'])
def api_ses_kaydet():
    global whisper_metni, son_rapor, kontrol_modu, pompa_durumu, esp32, pompa_son_degisim_zamani
    global nem_kuru_sayac, nem_islak_sayac, yagmur_sayac
    
    try:
        # 1. Ses Kaydı Al ve input.wav olarak kaydet
        print(f"\n[>>>] {DURATION} Saniye Konuşun... Kayıt Başladı.")
        ses_verisi = sd.rec(int(DURATION * SAMPLE_RATE), samplerate=SAMPLE_RATE, channels=1, dtype='int16')
        sd.wait()
        wavfile.write(AUDIO_FILE, SAMPLE_RATE, ses_verisi)
        print("[✓] Ses kaydı tamamlandı.")

        # 2. Transkripsiyon (Lokal Whisper-small CPU)
        print("[...] Whisper ses dosyasını çözümlüyor...")
        segments, _ = whisper_model.transcribe(AUDIO_FILE, language="tr", beam_size=5)
        whisper_metni = "".join([s.text for s in segments]).strip()
        print(f"[Whisper Çıktısı]: '{whisper_metni}'")
        
        if not whisper_metni:
            whisper_metni = "[Hiçbir ses algılanamadı]"
            return jsonify({"status": "no_audio"})

        # 3. Aşama: Eğitilmiş Yerel Türkçe BERT Modeli ile Niyet Analizi
        print("[...] Komut anlamlandırılması için Yerel Türkçe BERT modeline soruluyor...")
        yerel_karar = bert_komut_siniflandir(whisper_metni)
        print(f"[BERT Tahmini]: {yerel_karar}")


        # 5. Kararın Uygulanması ve Raporlama
        if "POMPA_AC" in yerel_karar:
            kontrol_modu = "MANUEL"
            esp32.write(b"POMPA_AC\n")
            pompa_durumu = "ACIK"
            pompa_son_degisim_zamani = time.time()
            son_rapor = "Sesli komut ile pompa manuel olarak açıldı."
            
        elif "POMPA_KAPAT" in yerel_karar:
            kontrol_modu = "MANUEL"
            esp32.write(b"POMPA_KAPAT\n")
            pompa_durumu = "KAPALI"
            pompa_son_degisim_zamani = time.time()
            son_rapor = "Sesli komut ile pompa manuel olarak durduruldu."
            
        elif "OTOMATIK_MOD" in yerel_karar:
            kontrol_modu = "OTOMATIK"
            # Mod değişiminde kilit koymadan sayaçlar sıfırlanır, hızlı reaksiyon sağlanır.
            nem_kuru_sayac = 0
            nem_islak_sayac = 0
            yagmur_sayac = 0
            son_rapor = "Sistem kontrolü otomatik (otonom) moda devredildi. Toprak ve yağmur durumuna göre sulama yapılacak."
            
        elif "DURUM_BILGISI" in yerel_karar:
            # Güncel sensör durumlarını alalım
            analog_nem = son_sensor_verisi['nem']
            analog_yagmur = son_sensor_verisi['yagmur']
            temp = son_sensor_verisi['temp']
            hum = son_sensor_verisi['hum']
            
            nem_m = "Kuru (Suya ihtiyacı var)" if analog_nem > 2800 else ("İdeal nemlilikte" if analog_nem > 3500 else "Aşırı ıslak/su birikintili")
            yagmur_m = "Yağmur yağmıyor, hava açık" if analog_yagmur > 3000 else "Sağanak yağmur var"

            print("[...] Lokal durum raporu hazırlanıyor...")
            son_rapor = f"Sera Durum Raporu (Emre):\n" \
                        f"- Kontrol Modu: {kontrol_modu}\n" \
                        f"- Pompa Durumu: POMPA {pompa_durumu}\n" \
                        f"- Toprak Nem Seviyesi: {nem_m} ({analog_nem})\n" \
                        f"- Yağış Durumu: {yagmur_m} ({analog_yagmur})\n\n" \
                        f"Tüm sistemler yerel (offline) olarak kontrol edilmektedir."


    except Exception as e:
        son_rapor = f"Asistan işlemi sırasında hata oluştu: {e}"
        print(f"[!] Hata: {e}")

    return jsonify({"status": "processed"})

# --- 7. ANA PROGRAM BAŞLANGICI ---
if __name__ == "__main__":
    # ESP32 Seri Port Bağlantısı
    try:
        esp32 = serial.Serial(SERIAL_PORT, BAUD_RATE, timeout=1)
        time.sleep(2)  # ESP32'nin resetlenip açılmasını bekleme
        print(f"[✓] ESP32 Bağlantısı Başarılı: {SERIAL_PORT}")
    except Exception as e:
        print(f"[!] ESP32 bağlantı hatası: {e}\nLütfen PORT ({SERIAL_PORT}) ayarını ve kabloyu kontrol edin!")
        exit()

    # Arka planda ESP32'yi dinleyecek iş parçacığı (Thread) başlatılıyor
    donanim_thread = threading.Thread(target=esp32_dinle, daemon=True)
    donanim_thread.start()

    # Flask Sunucusunu Çalıştır
    print("\n🌐 Web Dashboard Başlatılıyor! Tarayıcınızdan şu adrese gidin: http://127.0.0.1:5000")
    app.run(host='0.0.0.0', port=5000, debug=False, use_reloader=False)