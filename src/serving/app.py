# ============================================
# STEP 4: API untuk Prediksi Sentimen
# ============================================
# File ini tugasnya:
# 1. Load model yang sudah dilatih
# 2. Terima teks dari user lewat HTTP request
# 3. Prediksi sentimen (positif/negatif)
# 4. Kirim balik hasilnya

# --- Import Library ---
import json                    # Untuk baca file JSON
import math                    # Untuk perhitungan matematika
import time                    # Untuk hitung kecepatan prediksi
from pathlib import Path       # Untuk kerja dengan file

import joblib                  # Untuk load model dari file .pkl
from fastapi import FastAPI    # Framework untuk bikin API
from pydantic import BaseModel, Field  # Untuk validasi input/output


# --- Bikin Aplikasi FastAPI ---
# Ini kayak bikin "toko" baru
app = FastAPI(
    title="Sentiment Analysis API",
    description="Kirim teks review → dapat prediksi sentimen",
    version="0.1.0",
)


# --- Path ke File Model ---
MODEL_PATH = "models/best_model.pkl"              # Model SVM terbaik kita
VECTORIZER_PATH = "models/tfidf_vectorizer.pkl"   # TF-IDF vectorizer
METADATA_PATH = "models/metadata.json"            # Info tentang model

# Variabel global untuk simpan model
# (di-load sekali waktu server nyala, biar gak load ulang tiap request)
model = None
vectorizer = None
metadata = {}


# --- Load Model Waktu Server Nyala ---
@app.on_event("startup")
def load_artifacts():
    """
    Fungsi ini jalan OTOMATIS waktu server dinyalain.
    Tugasnya: load model + vectorizer ke memori.
    
    Kenapa di startup? Biar gak perlu baca file setiap ada request.
    Load sekali, pakai berkali-kali.
    """
    # global = pakai variabel yang di atas (bukan bikin variabel baru)
    global model, vectorizer, metadata

    # Cek dulu file-nya ada gak
    if not Path(MODEL_PATH).exists():
        raise RuntimeError(f"Model tidak ditemukan di {MODEL_PATH}. Jalankan training dulu!")

    if not Path(VECTORIZER_PATH).exists():
        raise RuntimeError(f"Vectorizer tidak ditemukan di {VECTORIZER_PATH}.")

    # Load model dan vectorizer
    model = joblib.load(MODEL_PATH)
    vectorizer = joblib.load(VECTORIZER_PATH)

    # Load metadata (info model)
    if Path(METADATA_PATH).exists():
        with open(METADATA_PATH) as f:
            metadata = json.load(f)

    print(f"Model loaded: {metadata.get('model_name', 'unknown')}")


# --- Definisi Request & Response ---
# Ini kayak "formulir" — apa yang boleh dikirim dan apa yang dikembalikan

class PredictRequest(BaseModel):
    """Formulir input: user harus kirim field 'text'."""
    text: str = Field(..., min_length=1, description="Teks yang mau dianalisis")


class PredictResponse(BaseModel):
    """Formulir output: yang dikembalikan ke user."""
    sentiment: str       # "positive" atau "negative"
    confidence: float    # Seberapa yakin model (0.0 - 1.0)
    label: int           # 0 = negatif, 1 = positif


# --- Endpoint 1: Health Check ---
@app.get("/health")
def health_check():
    """
    GET /health
    
    Fungsinya: cek apakah server masih hidup.
    Kayak nanya "halo, kamu masih nyala gak?"
    
    Ini standar di semua API production.
    """
    return {
        "status": "healthy",
        "model_loaded": model is not None,
    }


# --- Endpoint 2: Model Info ---
@app.get("/model-info")
def model_info():
    """
    GET /model-info
    
    Fungsinya: kasih tau model apa yang sedang dipakai.
    Berguna untuk monitoring di production.
    """
    return metadata


# --- Endpoint 3: Prediksi Sentimen ---
@app.post("/predict")
def predict(request: PredictRequest):
    """
    POST /predict
    
    Ini endpoint utama!
    User kirim: {"text": "This movie was great!"}
    API jawab:  {"sentiment": "positive", "confidence": 0.94, "label": 1}
    
    Alur di dalam:
    1. Terima teks dari user
    2. Ubah teks jadi angka (pakai vectorizer)
    3. Minta model prediksi
    4. Hitung confidence (seberapa yakin)
    5. Kirim balik hasilnya
    """
    start = time.time()    # Catat waktu mulai

    # 1. Ubah teks jadi angka (TF-IDF)
    X = vectorizer.transform([request.text])

    # 2. Prediksi
    prediction = model.predict(X)[0]     # 0 = negatif, 1 = positif
    sentiment = "positive" if prediction == 1 else "negative"

    # 3. Hitung confidence (seberapa yakin model)
    if hasattr(model, "predict_proba"):
        # Kalau model punya predict_proba (LogReg, NaiveBayes)
        proba = model.predict_proba(X)[0]
        confidence = float(max(proba))
    elif hasattr(model, "decision_function"):
        # Kalau model pakai decision_function (SVM)
        # Ubah ke angka 0-1 pakai sigmoid
        decision = model.decision_function(X)[0]
        confidence = 1 / (1 + math.exp(-abs(float(decision))))
    else:
        confidence = 1.0

    elapsed = time.time() - start    # Hitung berapa lama
    print(f"Prediksi: {sentiment} ({confidence:.3f}) dalam {elapsed:.3f}s")

    # 4. Kirim balik
    return PredictResponse(
        sentiment=sentiment,
        confidence=round(confidence, 4),
        label=int(prediction),
    )