from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import joblib
import pandas as pd
import numpy as np
import os
import uvicorn

app = FastAPI(title="Futbolcu Reyting API")

# CORS İzni
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Dosya Yolları
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS_DIR = os.path.join(BASE_DIR, 'models')
DATA_PATH = os.path.join(BASE_DIR, 'data', 'SoccerPlayersData.csv')

models = {}
features = {}
imputers = {}
full_dataset = None

# --- CSV ile Mobil Uygulama Arasındaki İsim Sözlüğü ---
# Sol taraf: CSV'deki isim (Dataset)
# Sağ taraf: Mobil Uygulamadaki isim (Flutter)
COLUMN_MAPPING = {
    'shot_on_target': 'shots_on_target',  # İşte o sinsi hata burada düzeltiliyor!
    'shot_off_target': 'shots_off_target',
}

# Bunun tersini de oluştur (Tahmin yaparken geri çevirmek için)
REVERSE_MAPPING = {v: k for k, v in COLUMN_MAPPING.items()}


def load_and_clean_data():
    global full_dataset
    print("Veri seti yükleniyor...")
    df = pd.read_csv(DATA_PATH)

    # 1. Yüzdeleri Temizle
    for col in df.columns:
        if df[col].dtype == object and df[col].astype(str).str.contains('%').any():
            df[col] = df[col].astype(str).str.replace('%', '').replace('nan', np.nan)
            df[col] = pd.to_numeric(df[col], errors='coerce') / 100

    # 2. Kritik Sayısal Sütunları ZORLA Sayıya Çevir
    # (accurate_passes bazen metin olarak kalabiliyor, bunu engelliyoruz)
    critical_cols = ['accurate_passes', 'goals', 'total_shots', 'shot_on_target', 'assists', 'minutes_played']
    for col in critical_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors='coerce').fillna(0)

    full_dataset = df.fillna(0)
    print("Veri seti tertemiz ve hazır.")


def load_models():
    roles = ['Keeper', 'Defender', 'Midfielder', 'Attacker']
    try:
        for role in roles:
            models[role] = joblib.load(os.path.join(MODELS_DIR, f'model_{role}.pkl'))
            features[role] = joblib.load(os.path.join(MODELS_DIR, f'features_{role}.pkl'))
            imputers[role] = joblib.load(os.path.join(MODELS_DIR, f'imputer_{role}.pkl'))
        print("Modeller yüklendi.")
    except Exception as e:
        print(f"Model yükleme hatası: {e}")


load_and_clean_data()
load_models()


class PredictionRequest(BaseModel):
    role: str
    stats: dict


class SearchRequest(BaseModel):
    player_name: str


@app.post("/predict")
def predict_rating(request: PredictionRequest):
    role = request.role
    if role not in models:
        raise HTTPException(status_code=400, detail="Geçersiz mevki.")

    # Gelen veriyi (shots_on_target) al
    stats = request.stats.copy()

    # Modelin diline çevir (shots_on_target -> shot_on_target)
    for app_key, csv_key in REVERSE_MAPPING.items():
        if app_key in stats:
            stats[csv_key] = stats.pop(app_key)

    input_data = pd.DataFrame([stats])
    expected_features = features[role]

    # Eksikleri tamamla
    for col in expected_features:
        if col not in input_data.columns:
            input_data[col] = 0

    input_data = input_data[expected_features]
    input_imputed = imputers[role].transform(input_data)
    prediction = models[role].predict(input_imputed)[0]

    return {"role": role, "predicted_rating": round(prediction, 2)}


@app.post("/search")
def search_player(request: SearchRequest):
    if full_dataset is None:
        raise HTTPException(status_code=500, detail="Veri seti yüklenemedi.")

    name_query = request.player_name.lower()
    matches = full_dataset[full_dataset['name'].str.lower().str.contains(name_query)]

    if matches.empty:
        raise HTTPException(status_code=404, detail="Oyuncu bulunamadı.")

    results = []

    for index, row in matches.head(50).iterrows():
        stats = row.to_dict()
        clean_stats = {}

        # Veri tiplerini temizle
        for key, value in stats.items():
            if pd.isna(value):
                clean_stats[key] = 0.0
            elif isinstance(value, (int, float, np.integer, np.floating)):
                clean_stats[key] = float(value)
            else:
                clean_stats[key] = value

        # --- İSİM DÜZELTME (Mapping) ---
        # CSV'deki 'shot_on_target' ismini 'shots_on_target' yap
        for csv_key, app_key in COLUMN_MAPPING.items():
            if csv_key in clean_stats:
                clean_stats[app_key] = clean_stats.pop(csv_key)

        # Ekstra Güvenlik: accurate_passes 0 ise ve veri varsa düzelt
        # (Sadece çok zor durumda kalırsa hesaplasın)
        if clean_stats.get('accurate_passes', 0) == 0:
            if clean_stats.get('passes', 0) > 0 and clean_stats.get('pass_success', 0) > 0:
                clean_stats['accurate_passes'] = round(clean_stats['passes'] * clean_stats['pass_success'])

        results.append({
            "player_id": str(clean_stats.get('player_id', index)),
            "name": clean_stats.get('name', 'Bilinmiyor'),
            "role": clean_stats.get('role', 'Attacker'),
            "rating": clean_stats.get('rating', 0.0),
            "minutes_played": clean_stats.get('minutes_played', 0.0),
            "stats": clean_stats
        })

    return {"matches": results}


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)