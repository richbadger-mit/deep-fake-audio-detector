"""
server.py
=========
Thread-safe, production-grade backend API optimized for Windows architectures.
Safely processes heavy LightGBM calculations on a background threadpool.
"""

import os
import io
import numpy as np
import librosa
import joblib
from fastapi import FastAPI, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from fastapi.concurrency import run_in_threadpool
from scipy.fftpack import dct

app = FastAPI()

# Enable Cross-Origin Resource Sharing (CORS) for local dashboard communication
app.add_middleware(
    CORSMiddleware,
   allow_origins=["null", "http://localhost", "http://127.0.0.1"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ────────────────────────────────────────────────────────
# Pipeline Configurations
# ────────────────────────────────────────────────────────
SAMPLE_RATE  = 16_000          
DURATION_SEC = 4.0             
N_SAMPLES    = int(SAMPLE_RATE * DURATION_SEC)   
N_FILTER     = 70              
N_LFCC       = 60              
HOP_LENGTH   = 160             
WIN_LENGTH   = 400             
N_FFT        = 512             

MODEL_DIR = "./outputs"
model = joblib.load(os.path.join(MODEL_DIR, "baseline_model.pkl"))
scaler = joblib.load(os.path.join(MODEL_DIR, "scaler.pkl"))

def load_and_normalise_stream(file_stream) -> np.ndarray:
    waveform, _ = librosa.load(file_stream, sr=SAMPLE_RATE, mono=True)
    if len(waveform) < N_SAMPLES:
        pad_width = N_SAMPLES - len(waveform)
        waveform = np.pad(waveform, (0, pad_width), mode="constant")
    else:
        waveform = waveform[:N_SAMPLES]
    return waveform.astype(np.float32)

def _linear_filterbank(n_filters, n_fft, sr):
    freq_bins = np.linspace(0, sr / 2, n_fft // 2 + 1)
    filter_centres = np.linspace(0, sr / 2, n_filters + 2)
    filters = np.zeros((n_filters, len(freq_bins)), dtype=np.float32)
    for m in range(1, n_filters + 1):
        f_left, f_centre, f_right = filter_centres[m-1], filter_centres[m], filter_centres[m+1]
        for k, f in enumerate(freq_bins):
            if f_left <= f <= f_centre:
                filters[m - 1, k] = (f - f_left) / (f_centre - f_left + 1e-8)
            elif f_centre < f <= f_right:
                filters[m - 1, k] = (f_right - f) / (f_right - f_centre + 1e-8)
    return filters

def extract_lfcc(waveform):
    stft = librosa.stft(waveform, n_fft=N_FFT, hop_length=HOP_LENGTH, win_length=WIN_LENGTH)
    power_spec = np.abs(stft) ** 2
    filterbank = _linear_filterbank(N_FILTER, N_FFT, SAMPLE_RATE)
    log_energy = np.log(filterbank @ power_spec + 1e-8)
    lfcc = dct(log_energy, type=2, axis=0, norm="ortho")[:N_LFCC, :]
    delta = librosa.feature.delta(lfcc, order=1)
    delta2 = librosa.feature.delta(lfcc, order=2)
    features = np.vstack([lfcc, delta, delta2])
    return np.concatenate([features.mean(axis=1), features.std(axis=1)])

def process_and_predict(audio_content: bytes):
    """Heavy synchronous processing pipeline shifted away from main async loop."""
    audio_stream = io.BytesIO(audio_content)
    waveform = load_and_normalise_stream(audio_stream)
    features = extract_lfcc(waveform).reshape(1, -1)
    scaled_features = scaler.transform(features)
    
    prediction_class = int(model.predict(scaled_features)[0])
    probabilities = model.predict_proba(scaled_features)[0]
    confidence = float(probabilities[prediction_class] * 100)
    
    verdict = "Real (Human)" if prediction_class == 0 else "Deepfake (AI-Generated)"
    
    return {
        "status": "success",
        "verdict": verdict,
        "confidence": f"{confidence:.2f}%",
        "probabilities": {
            "real": f"{probabilities[0]*100:.2f}%",
            "deepfake": f"{probabilities[1]*100:.2f}%"
        }
    }

# ────────────────────────────────────────────────────────
# Safe Async Route Core
# ────────────────────────────────────────────────────────
@app.post("/predict")
async def predict_audio(file: UploadFile = File(...)):
    try:
        # Read file quickly into local memory
        audio_content = await file.read()
        
        # Safely offload ML math onto a dedicated parallel thread worker
        result = await run_in_threadpool(process_and_predict, audio_content)
        return result
        
    except Exception as e:
        return {"status": "error", "message": str(e)}

if __name__ == "__main__":
    import uvicorn
    # Single-worker orchestration mode preventing Windows process pooling clashes
    uvicorn.run("server:app", host="127.0.0.1", port=8000, reload=False, workers=1)