import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import numpy as np

# 1. Veri Setini Yükleme
df = pd.read_csv("hantavirus_dataset.csv")

# Eksik verileri ortalama ile dolduruyoruz (app.py ile birebir aynı olması için)
df['recovery_days'] = df['recovery_days'].fillna(df['recovery_days'].mean())

# Sütunları Seçme
X = df[['patient_age', 'temperature_celsius', 'recovery_days', 'population_density', 'air_quality_index']]
y = df['quarantine_days']

# 2. Veriyi Train (Eğitim) ve Test Olarak Bölme
# Verinin %80'i ile eğiteceğiz, %20'si ile yapay zekayı test edeceğiz
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 3. Modeli Eğitme
model = LinearRegression()
model.fit(X_train, y_train)

# 4. Tahmin Yapma ve Başarı Metriklerini Hesaplama
y_pred = model.predict(X_test)

r2 = r2_score(y_test, y_pred)
mae = mean_absolute_error(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))

# 5. Raporlama Ekranı
print("\n" + "="*50)
print("📊 HANTE VİRÜSÜ YAPAY ZEKA MODELİ DOĞRULUK RAPORU 📊")
print("="*50)
print(f"🔹 R-Kare (R²) Skoru         : %{r2 * 100:.2f}")
print(f"   (Açıklama: Model, karantina sürelerindeki değişimi %{r2 * 100:.1f} oranında doğru açıklıyor.)")
print("-"*50)
print(f"🔹 Ortalama Mutlak Hata (MAE): {mae:.2f} Gün")
print(f"   (Açıklama: Yapay zekanın yaptığı tahminler ortalama {mae:.1f} gün sapmaktadır.)")
print("-"*50)
print(f"🔹 Kök Ortalama Kare Hata (RMSE): {rmse:.2f} Gün")
print("="*50)
print("\n💡 NOT: Modelimiz sürekli bir sayı (Gün) tahmin ettiği için 'F1 Skoru' hesaplanamaz.")
print("Regresyon modellerinde başarı ölçütü yukarıdaki R² ve MAE değerleridir.\n")