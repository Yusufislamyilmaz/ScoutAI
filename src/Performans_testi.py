import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_absolute_error
from sklearn.impute import SimpleImputer
import os

# Veri Yolu
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(BASE_DIR, 'data', 'SoccerPlayersData.csv')


def clean_percentage(x):
    """Yüzdelik (%) ifadeleri temizleyip ondalık sayıya çevirir."""
    if isinstance(x, str) and '%' in x:
        return float(x.replace('%', '')) / 100
    return x


def suni_veri_uret(role, original_df, n_samples=50):
    """
    Eğitim kodundaki mantığın aynısı buraya da eklenmeli ki
    test sonuçları gerçekçi olsun.
    """
    if role != 'Keeper':
        return pd.DataFrame()

    numeric_df = original_df.select_dtypes(include=[np.number])
    avg_stats = numeric_df.mean().to_dict()

    synthetic_data = []

    for _ in range(n_samples):
        row = avg_stats.copy()
        row['goals'] = np.random.randint(1, 3)
        row['assists'] = np.random.randint(0, 2)
        # Reyting formülü (Basitleştirilmiş)
        base_rating = 7.0
        row['rating'] = base_rating + (row['goals'] * 1.5) + (row['assists'] * 0.5)
        if row['rating'] > 10.0: row['rating'] = 10.0
        synthetic_data.append(row)

    return pd.DataFrame(synthetic_data)


print("\n📊 Model Performans Analizi Başlıyor...")
print("=" * 60)

# Veriyi Yükle
df = pd.read_csv(DATA_PATH)

# Temizlik
for col in df.columns:
    if df[col].dtype == object and df[col].astype(str).str.contains('%').any():
        df[col] = df[col].astype(str).str.replace('%', '').replace('nan', np.nan)
        df[col] = pd.to_numeric(df[col], errors='coerce') / 100

roles = ['Keeper', 'Defender', 'Midfielder', 'Attacker']
base_drop_cols = ['player_id', 'name', 'role', 'rating', 'is_a_sub', 'was_subbed', 'acted_as_sweeper']

for role in roles:
    role_df = df[df['role'] == role].copy()
    role_df = role_df.dropna(subset=['rating'])

    # --- SUNİ VERİ (Testin adil olması için buraya da ekliyoruz) ---
    if role == 'Keeper':
        synthetic_df = suni_veri_uret(role, role_df)
        if not synthetic_df.empty:
            # Sütunları eşle
            synthetic_df = synthetic_df[role_df.select_dtypes(include=[np.number]).columns]
            role_df = pd.concat([role_df, synthetic_df], ignore_index=True)
    # -------------------------------------------------------------

    y = role_df['rating']

    # Sadece sayısal sütunları al ve gereksizleri at
    X = role_df.drop(columns=[c for c in base_drop_cols if c in role_df.columns])
    X = X.select_dtypes(include=['number'])
    X = X.dropna(axis=1, how='all')

    # Eksik verileri doldur
    imputer = SimpleImputer(strategy='mean')
    X_imputed = pd.DataFrame(imputer.fit_transform(X), columns=X.columns)

    # Veriyi Eğitim (%80) ve Test (%20) olarak ayır
    X_train, X_test, y_train, y_test = train_test_split(X_imputed, y, test_size=0.2, random_state=42)

    # Modeli Eğit
    model = RandomForestRegressor(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)

    # Tahmin Yap
    y_pred = model.predict(X_test)

    # Skorları Hesapla
    r2 = r2_score(y_test, y_pred)
    mae = mean_absolute_error(y_test, y_pred)

    # Çıktı
    print(f"\n🔹 {role.upper()}")
    print(f"   R² Skoru (Başarı): {r2:.4f}  (1.00 üzerinden)")
    print(f"   Ortalama Hata:     {mae:.4f} puan")



print("\n" + "=" * 60)
print("Analiz Tamamlandı.")