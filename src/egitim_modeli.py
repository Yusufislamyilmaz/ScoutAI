import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
import joblib
import os

# Dosya yollarını ayarla
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(BASE_DIR, 'data', 'SoccerPlayersData.csv')
MODELS_DIR = os.path.join(BASE_DIR, 'models')

if not os.path.exists(MODELS_DIR):
    os.makedirs(MODELS_DIR)


def veri_temizle_ve_hazirla(df):
    for col in df.columns:  # 1. Bütün sütunları tek tek gez
        if df[col].dtype == object:  # 2. Eğer sütun "Sayı" değil de "Yazı" (Object) ise...
            if df[col].astype(str).str.contains('%').any(): # 3. Ve içinde "%" işareti geçiyorsa...
                # 4. "%" işaretini sil, "nan" yazısını boşluğa çevir
                df[col] = df[col].astype(str).str.replace('%', '').replace('nan', np.nan)
                # 5. Metni sayıya çevir ve 100'e böl (Örn: 85 -> 0.85)
                df[col] = pd.to_numeric(df[col], errors='coerce') / 100
    return df


def egitim_baslat():
    print("Veri yükleniyor...")
    df = pd.read_csv(DATA_PATH)
    df = veri_temizle_ve_hazirla(df)

    roles = ['Keeper', 'Defender', 'Midfielder', 'Attacker']

    # ARTIK SADECE BUNLARI SİLİYORUZ (Mevkiye özel silme yapmıyoruz)
    # Gol, Asist, Pas vs. herkes için kalacak!
    base_drop_cols = ['player_id', 'name', 'role', 'rating', 'is_a_sub', 'was_subbed', 'acted_as_sweeper']

    for role in roles:
        print(f"\n--- {role} (Mevki) Modeli Eğitiliyor ---")

        role_df = df[df['role'] == role].copy()  #filtreleme

        # Hedef değişkeni boş olanları temizle
        role_df = role_df.dropna(subset=['rating'])

        if role_df.empty:
            continue

        y = role_df['rating']

        # Gereksiz (ID, İsim) sütunları at
        X = role_df.drop(columns=[c for c in base_drop_cols if c in role_df.columns])

        # Sadece sayısal sütunları al
        X = X.select_dtypes(include=['number'])

        # Tamamı boş olan sütunları temizle (Yine de veri setinde hiç yoksa silsin)
        X = X.dropna(axis=1, how='all')

        # Eksikleri doldur
        imputer = SimpleImputer(strategy='mean')
        X_imputed = pd.DataFrame(imputer.fit_transform(X), columns=X.columns)

        # Modeli Eğit
        model = RandomForestRegressor(n_estimators=100, random_state=42)
        model.fit(X_imputed, y)

        # Kaydet
        joblib.dump(model, os.path.join(MODELS_DIR, f'model_{role}.pkl'))
        joblib.dump(list(X.columns), os.path.join(MODELS_DIR, f'features_{role}.pkl'))
        joblib.dump(imputer, os.path.join(MODELS_DIR, f'imputer_{role}.pkl'))

        print(f"--> {role} modeli kaydedildi. (Özellik Sayısı: {len(X.columns)})")


if __name__ == "__main__":
    egitim_baslat();