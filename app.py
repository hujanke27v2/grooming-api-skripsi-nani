import json
from pathlib import Path
from typing import List, Optional

import joblib
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from preprocessing import preprocess_satu_teks

BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"
EVAL_FILE = MODELS_DIR / "evaluation_metrics.json"
WINDOW_SIZE = 5

app = FastAPI(title="API Deteksi Online Grooming PAN12 (W=5)")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Muat vectorizer & model W=5 sekali saat API aktif
vectorizer = joblib.load(MODELS_DIR / "tfidf_vectorizer.joblib")
model_svm = joblib.load(MODELS_DIR / "svm_linear_pan12.joblib")


class ChatInput(BaseModel):
    text: str
    history: Optional[List[str]] = None  # Opsional: riwayat pesan sebelumnya dari pengirim sama


@app.get("/")
def health_check():
    return {
        "status": "ok",
        "message": "API Deteksi Online Grooming aktif",
        "window_size": WINDOW_SIZE,
    }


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
    # Ambil maksimal (WINDOW_SIZE - 1) pesan sebelumnya + pesan terbaru
    riwayat_sebelumnya = data.history or []
    pesan_window = (riwayat_sebelumnya + [data.text])[-WINDOW_SIZE:]

    # Preprocess tiap pesan satu per satu, lalu gabung dengan spasi (identik dengan training W=5)
    token_window = []
    for pesan in pesan_window:
        bersih = preprocess_satu_teks(str(pesan))
        if bersih:
            token_window.append(bersih)

    teks_window = " ".join(token_window).strip()
    teks_terbaru_bersih = preprocess_satu_teks(data.text)

    if not teks_window:
        return {
            "text_asli": data.text,
            "text_bersih": "",
            "text_terbaru_bersih": teks_terbaru_bersih,
            "window_count": 0,
            "window_size": WINDOW_SIZE,
            "label": 0,
            "prediksi": "Normal",
            "skor_svm": 0.0,
            "catatan": "Teks tidak memiliki token valid setelah preprocessing",
        }

    fitur = vectorizer.transform([teks_window])
    label = int(model_svm.predict(fitur)[0])
    skor = float(model_svm.decision_function(fitur)[0])

    return {
        "text_asli": data.text,
        "text_bersih": teks_window,
        "text_terbaru_bersih": teks_terbaru_bersih,
        "window_count": len(token_window),
        "window_size": WINDOW_SIZE,
        "label": label,
        "prediksi": "Grooming" if label == 1 else "Normal",
        "skor_svm": round(skor, 4),
    }