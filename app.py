import json
from pathlib import Path

import joblib
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from preprocessing import preprocess_satu_teks

BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"
EVAL_FILE = MODELS_DIR / "evaluation_metrics.json"

app = FastAPI(title="API Deteksi Online Grooming PAN12")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Muat vectorizer & model sekali saat API aktif
vectorizer = joblib.load(MODELS_DIR / "tfidf_vectorizer_rus.joblib")
model_svm = joblib.load(MODELS_DIR / "svm_linear_pan12_rus.joblib")


class ChatInput(BaseModel):
    text: str


@app.get("/")
def health_check():
    return {"status": "ok", "message": "API Deteksi Online Grooming aktif"}


@app.get("/evaluation")
def get_evaluation():
    if not EVAL_FILE.exists():
        raise HTTPException(
            status_code=404,
            detail="File evaluation_metrics.json belum tersedia di folder models/.",
        )
    with EVAL_FILE.open("r", encoding="utf-8") as f:
        return json.load(f)


@app.post("/predict")
def predict(data: ChatInput):
    teks_bersih = preprocess_satu_teks(data.text)

    if not teks_bersih:
        return {
            "text_asli": data.text,
            "text_bersih": "",
            "label": 0,
            "prediksi": "Normal",
            "skor_svm": 0.0,
            "catatan": "Teks tidak memiliki token valid setelah preprocessing",
        }

    fitur = vectorizer.transform([teks_bersih])
    label = int(model_svm.predict(fitur)[0])
    skor = float(model_svm.decision_function(fitur)[0])

    return {
        "text_asli": data.text,
        "text_bersih": teks_bersih,
        "label": label,
        "prediksi": "Grooming" if label == 1 else "Normal",
        "skor_svm": round(skor, 4),
    }