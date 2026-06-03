import torch
from transformers import BertTokenizer, BertForSequenceClassification

# İnce ayar yaptığımız modelin klasör yolu
MODEL_PATH = "./bert_command_model"

print("[...] Turkce BERT modeli yukleniyor, lutfen bekleyin...")
try:
    tokenizer = BertTokenizer.from_pretrained(MODEL_PATH)
    model = BertForSequenceClassification.from_pretrained(MODEL_PATH)
    model.eval()
    print("[OK] Model basariyla yuklendi! Test etmeye hazir.")
except Exception as e:
    print(f"[HATA] Model yuklenirken sorun olustu. Once egitim yapildigindan emin olun: {e}")
    exit()

mapping = {
    0: "POMPA_AC (Sulamayi Baslat)",
    1: "POMPA_KAPAT (Sulamayi Durdur)",
    2: "OTOMATIK_MOD (Otomatik Modu Aktif Et)",
    3: "DURUM_BILGISI (Sera Durum Raporunu Oku)"
}

print("\n=======================================================")
print("Turkce BERT Modeli Test Konsolu")
print("Cikmak icin 'exit' veya 'cikis' yazabilirsiniz.")
print("=======================================================")

while True:
    try:
        metin = input("\nTest edilecek komut cumlesini girin: ")
        if metin.lower() in ['exit', 'cikis', 'quit']:
            print("Test konsolu kapatiliyor. Iyi gunler!")
            break
        if not metin.strip():
            continue
            
        # Giriş metnini tokenize et ve modele gönder
        inputs = tokenizer(metin, return_tensors="pt", padding=True, truncation=True, max_length=32)
        
        with torch.no_grad():
            outputs = model(**inputs)
            logits = outputs.logits
            pred_class = torch.argmax(logits, dim=1).item()
            
            # Sinif skorlarini (olasiliklari) softmax ile görelim
            probabilities = torch.softmax(logits, dim=1).flatten()
            confidence = probabilities[pred_class].item() * 100
            
        print(f"-> Tahmin Edilen Karar: {mapping[pred_class]}")
        print(f"-> Model Guven Orani   : %{confidence:.2f}")
        
    except KeyboardInterrupt:
        print("\nTest konsolu kapatiliyor.")
        break
    except Exception as e:
        print(f"[!] Hata olustu: {e}")
