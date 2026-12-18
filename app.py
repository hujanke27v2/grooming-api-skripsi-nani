# app.py
import joblib
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from preprocessing import preprocess_satu_teks

app = FastAPI(title="API Deteksi Online Grooming PAN12")

# Izinkan akses dari aplikasi web/frontend (nanti batasi ke domain aslimu jika perlu)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Muat vectorizer & model sekali saat API aktif
vectorizer = joblib.load("models/tfidf_vectorizer.joblib")
model_svm = joblib.load("models/svm_linear_pan12.joblib")


class ChatInput(BaseModel):
    text: str


@app.get("/")
def health_check():
    return {"status": "ok", "message": "API Deteksi Online Grooming aktif"}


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