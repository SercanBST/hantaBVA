import firebase_admin
from firebase_admin import credentials, firestore
import pandas as pd
from flask import Flask, render_template, request, jsonify
from sklearn.linear_model import LinearRegression
from datetime import datetime # Zaman kaydı için

app = Flask(__name__)

# =========================================================
# 🔥 1. BULUT VERİ TABANI (FIREBASE) BAĞLANTISI 🔥
# =========================================================
try:
    # Klasöründeki 'firebase_key.json' dosyasını okuyarak Firebase'e bağlanıyoruz
    cred = credentials.Certificate("firebase_key.json")
    firebase_admin.initialize_app(cred)
    db = firestore.client()
    print("✅ Firebase bulut bağlantısı başarıyla kuruldu!")
except Exception as e:
    print(f"❌ Firebase bağlantı hatası! Lütfen 'firebase_key.json' dosyasını kontrol edin: {e}")

# =========================================================
# 🤖 2. YAPAY ZEKA MODELİNİN EĞİTİLMESİ 🤖
# =========================================================
# Orijinal Kaggle veri setini yüklüyoruz
df = pd.read_csv("hantavirus_dataset.csv")

# recovery_days sütunundaki eksik (boş) verileri ortalama ile dolduruyoruz
df['recovery_days'] = df['recovery_days'].fillna(df['recovery_days'].mean())

# Veri setindeki tüm sayısal tahmin edici sütunları seçiyoruz
X = df[['patient_age', 'temperature_celsius', 'recovery_days', 'population_density', 'air_quality_index']]
y = df['quarantine_days'] # Yapay zekanın tahmin edeceği hedef değer

# Basit Doğrusal Regresyon modelimizi eğitiyoruz
model = LinearRegression()
model.fit(X, y)

# =========================================================
# 🌐 3. WEB SİTESİ ROTALARI VE TAHMİN MOTORU 🌐
# =========================================================

@app.route("/")
def home():
    # Tarayıcı açıldığında templates/index.html sayfasını ekrana getirir
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json()
    
    # 1. Web sitesindeki formdan gelen verileri alıp Python'ın anlayacağı formata getiriyoruz
    girdi_verisi = pd.DataFrame([{
        'patient_age': float(data['age']),
        'temperature_celsius': float(data['temp']),
        'recovery_days': float(data['recovery']),
        'population_density': float(data['pop_density']),
        'air_quality_index': float(data['aqi'])
    }])
    
    # 2. Yapay zeka modelini çalıştırıp tahmini karantina gününü hesaplıyoruz
    tahmin_sonucu = model.predict(girdi_verisi)[0]
    
    # Uçuk veya negatif (- Gün) sonuç çıkmasını engellemek için alt sınır koyup yuvarlıyoruz
    tahmin_sonucu = max(0, round(tahmin_sonucu, 1))
    
    # 3. 💾 ELDE EDİLEN TÜM VERİLERİ BULUTA (FIREBASE FIRESTORE) FIRLATIYORUZ 💾
    try:
        veri_paketi = {
            'hasta_yasi': float(data['age']),
            'vucut_sicakligi': float(data['temp']),
            'iyilesme_suresi': float(data['recovery']),
            'nufus_yogunlugu': float(data['pop_density']),
            'hava_kalitesi': float(data['aqi']),
            'tahmin_edilen_karantina': tahmin_sonucu,
            'islem_tarihi': datetime.now() # Verinin buluta kaydedildiği anın zaman damgası
        }
        
        # Firestore içinde otomatik olarak 'tahminler' koleksiyonu oluşturup veriyi ekler
        db.collection("tahminler").add(veri_paketi)
        print("🚀 Veri paketi Firebase bulut veri tabanına başarıyla uçuruldu!")
    except Exception as e:
        print(f"❌ Veri Firebase'e yazılırken bir hata oluştu: {e}")
        
    # 4. Hesaplanan sonucu ekranda göstermesi için tarayıcıya (HTML'e) geri yolluyoruz
    return jsonify({"prediction": tahmin_sonucu})

if __name__ == "__main__":
    app.run(debug=True)