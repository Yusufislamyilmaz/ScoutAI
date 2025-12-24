import streamlit as st
import joblib
import pandas as pd
import os
import numpy as np

# Sayfa Ayarları
st.set_page_config(page_title="Futbolcu Reyting Uzmanı", layout="centered")

# Dosya Yolları
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS_DIR = os.path.join(BASE_DIR, 'models')

st.title("⚽ Futbolcu Reyting Tahmincisi")
st.write("Oyuncunun istatistiklerini girin, yapay zeka reytingini tahmin etsin.")

# 1. Mevki Seçimi
role = st.selectbox("Oyuncu Mevkisi Seçin:", ['Keeper', 'Defender', 'Midfielder', 'Attacker'])

# Seçilen mevkiye göre modeli ve özellikleri yükle
try:
    model = joblib.load(os.path.join(MODELS_DIR, f'model_{role}.pkl'))
    feature_names = joblib.load(os.path.join(MODELS_DIR, f'features_{role}.pkl'))
    imputer = joblib.load(os.path.join(MODELS_DIR, f'imputer_{role}.pkl'))
except FileNotFoundError:
    st.error("Model dosyaları bulunamadı! Lütfen önce 'egitim_modeli.py' dosyasını çalıştırın.")
    st.stop()

# 2. Veri Giriş Formu
st.subheader(f"{role} İstatistikleri")

input_data = {}

# Kullanıcıyı yormamak için özellik önemine göre sıralama yapılabilir ama
# şimdilik modeldeki sırayla inputları oluşturalım.
# İpucu: Streamlit'te yan yana göstermek için columns kullanabiliriz.

cols = st.columns(2)  # Ekranı 2 sütuna böl

for i, feature in enumerate(feature_names):
    col = cols[i % 2]  # Sırayla sol ve sağ sütuna ekle

    # Kullanıcı dostu etiketler (İngilizce terimleri Türkçeleştirebiliriz ileride)
    # Varsayılan değer olarak 0 atıyoruz.
    val = col.number_input(f"{feature}", min_value=0.0, step=1.0, value=0.0)
    input_data[feature] = val

# 3. Tahmin Butonu
if st.button("Reytingi Hesapla 🚀"):
    # Veriyi DataFrame'e çevir
    df_input = pd.DataFrame([input_data])

    # Model eğitilirken kullanılan imputer ile üzerinden geç (garanti olsun)
    df_imputed = pd.DataFrame(imputer.transform(df_input), columns=feature_names)

    # Tahmin yap
    prediction = model.predict(df_imputed)[0]

    # Sonucu Göster
    st.success(f"Tahmini Reyting: {prediction:.2f}")

    # Yorum Ekle
    if prediction >= 7.0:
        st.balloons()
        st.write("🌟 Harika bir performans!")
    elif prediction >= 6.0:
        st.write("✅ Ortalama üstü performans.")
    else:
        st.write("⚠️ Geliştirilmesi gereken performans.")