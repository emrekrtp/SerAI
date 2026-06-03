#include <DHT.h>

#define YAGMUR_PIN 34  // Yağmur sensörü analog giriş
#define NEM_PIN 32     // Toprak nemi sensörü analog giriş
#define ROLE_PIN 25    // Röle kontrol pini

#define DHTPIN 23      // DHT22 DATA pini GPIO 23'e bağlanmalı!
#define DHTTYPE DHT22  // Sensör tipi DHT22

DHT dht(DHTPIN, DHTTYPE);

unsigned long sonZaman = 0;
const long aralik = 1000; // 1 saniyede bir veri gönder

// ELEKTRİKSEL GÜRÜLTÜYÜ ENGELLEMEK İÇİN YAZILIMSAL FİLTRE
int filtreliOkuma(int pin) {
  long toplam = 0;
  const int ornekSayisi = 30; // 30 kez hızlıca oku ve ortalamasını al
  
  for(int i = 0; i < ornekSayisi; i++) {
    toplam += analogRead(pin);
    delayMicroseconds(500); // Okumalar arasında mikro saniyelik boşluk bırak
  }
  return toplam / ornekSayisi;
}

void setup() {
  Serial.begin(115200); 
  
  pinMode(YAGMUR_PIN, INPUT);
  pinMode(NEM_PIN, INPUT);
  pinMode(ROLE_PIN, INPUT); // Kullanıcının orijinal tri-state başlatması
  
  dht.begin(); // DHT22 başlatılıyor
}

void loop() {
  // PYTHON'DAN GELEN KOMUTLARI DİNLE
  if (Serial.available() > 0) {
    String komut = Serial.readStringUntil('\n');
    komut.trim(); 
    
    if (komut == "POMPA_AC") {
      pinMode(ROLE_PIN, OUTPUT);
      digitalWrite(ROLE_PIN, LOW); 
    } 
    else if (komut == "POMPA_KAPAT") {
      pinMode(ROLE_PIN, INPUT); 
    }
  }

  // HER SANİYE FİLTRELENMİŞ VERİLERİ JSON OLARAK GÖNDER
  unsigned long suAn = millis();
  if (suAn - sonZaman >= aralik) {
    sonZaman = suAn;
    
    // Filtreli analog okumalar yapılıyor
    int yagmurDeger = filtreliOkuma(YAGMUR_PIN);
    int nemDeger = filtreliOkuma(NEM_PIN);
    
    // DHT22'den sıcaklık ve nem değerleri okunuyor
    float t = dht.readTemperature(); // Sıcaklık (°C)
    float h = dht.readHumidity();    // Hava Nemi (%)
    
    // Okuma hatalarını kontrol et (Okuma başarısızsa 0.0 gönder)
    if (isnan(t)) t = 0.0;
    if (isnan(h)) h = 0.0;
    
    // Python'ın okuyabilmesi için mutlaka başında "DATA:" öneki olmalıdır!
    Serial.print("DATA:{\"nem\":");
    Serial.print(nemDeger);
    Serial.print(",\"yagmur\":");
    Serial.print(yagmurDeger);
    Serial.print(",\"temp\":");
    Serial.print(t);
    Serial.print(",\"hum\":");
    Serial.print(h);
    Serial.println("}");
  }
}