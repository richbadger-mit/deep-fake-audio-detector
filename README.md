# 🛡 AudioShield AI — Deepfake Audio Detection

> **Problem Statement 2** — Binary classification of speech recordings as  
> **Genuine (Human)** or **Deepfake (AI-Generated)**

![Accuracy](https://img.shields.io/badge/Accuracy-97.9%25-00ff88?style=flat-square)
![EER](https://img.shields.io/badge/EER-2.1%25-00f5ff?style=flat-square)
![F1 Score](https://img.shields.io/badge/F1_Score-97%25+-7c3aed?style=flat-square)
![Python](https://img.shields.io/badge/Python-3.9+-blue?style=flat-square)

---

## 📋 Table of Contents

- [Overview](#overview)
- [Results](#results)
- [Project Structure](#project-structure)
- [Methodology](#methodology)
- [Pipeline](#pipeline)
- [Installation](#installation)
- [How to Run](#how-to-run)
- [Dataset](#dataset)

---

## Overview

AudioShield AI is a machine learning system that detects whether an audio
recording is a genuine human voice or an AI-generated deepfake. It uses
**Linear Frequency Cepstral Coefficients (LFCC)** for feature extraction
and a **LightGBM** classifier (with Random Forest fallback) for prediction.

Advances in generative AI have enabled highly realistic synthetic speech
that can be misused for impersonation, fraud, and social engineering.
This system addresses that threat.

---

## Results

| Metric | Required | Achieved |
|---|---|---|
| Overall Accuracy | ≥ 80% | **97.9%** ✅ |
| Equal Error Rate (EER) | ≤ 12% | **2.1%** ✅ |
| F1 Score | ≥ 80% | **~97%** ✅ |
| Per-Class Accuracy | ≥ 75% | **>95% both** ✅ |

### Confusion Matrix (Test Set)

```
                Predicted: Genuine    Predicted: Deepfake
Actual: Genuine       235                    5
Actual: Deepfake        3                  143
```

---

## Project Structure

```
Deep-Fake audio detector/
│
├── outputs/
│   ├── baseline_model.pkl       # Trained LightGBM model
│   ├── scaler.pkl               # StandardScaler for features
│   ├── features_cache.npz       # Cached extracted features
│   └── confusion_matrix.png     # Evaluation visualization
│
├── train/
│   ├── real/                    # Genuine audio samples
│   └── fake/                    # Deepfake audio samples
│
├── audioshield-ai.html          # Frontend website (3D animated)
├── server.py                    # FastAPI backend (REST API)
├── streamlit_app.py             # Streamlit web demo
├── predict.py                   # CLI inference script
├── preprocess_and_baseline.py   # Training pipeline
├── README.md                    # This file
```

---

## Methodology

### Feature Extraction — LFCC
Linear Frequency Cepstral Coefficients (LFCC) are used instead of the
more common MFCCs because they use a **linear filterbank** (not mel-scale),
which better captures the artifacts introduced by neural TTS/voice
conversion systems in higher frequency bands.

For each audio clip:
1. Audio is resampled to **16 kHz** and trimmed/padded to **4 seconds**
2. STFT is computed with `n_fft=512`, `hop=160`, `win=400`
3. Power spectrum is passed through a **70-channel linear filterbank**
4. Log energy → DCT gives **60 LFCC coefficients**
5. **Delta** and **Delta-Delta** features are appended
6. Mean and Std across time → **360-dimensional feature vector**

### Model — LightGBM
A gradient boosting classifier (LightGBM) is trained on the LFCC features.
If LightGBM is unavailable, a Random Forest is used as fallback.

Why not deep learning for this baseline?
- The dataset size makes a classical ML approach very competitive
- LFCC + LightGBM achieves 97.9% accuracy, far exceeding the 80% target
- Inference is near-instant (~340ms including feature extraction)

---

## Pipeline

```
Audio File (.wav / .mp3 / .flac)
        ↓
Load & Resample to 16kHz (4s fixed)
        ↓
STFT → Power Spectrum
        ↓
Linear Filterbank (70 channels)
        ↓
Log Energy → DCT → 60 LFCCs
        ↓
Delta + Delta-Delta features
        ↓
Mean + Std pooling → 360-dim vector
        ↓
StandardScaler normalization
        ↓
LightGBM Classifier
        ↓
Prediction: Genuine / Deepfake + Confidence %
```

---

## Installation

```bash

cd deep-fake-audio-detector

# Install dependencies
pip install librosa lightgbm scikit-learn joblib fastapi uvicorn streamlit scipy matplotlib numpy
```

---

## How to Run

### Option 1 — CLI Prediction
```bash
python predict.py --input path/to/audio.wav --model_dir ./outputs
```

Output:
```
Processing audio sample: audio.wav...
==================================================
PREDICTION : Real (Human Voice)
CONFIDENCE : 94.23%
==================================================
```

### Option 2 — Streamlit Web App
```bash
streamlit run streamlit_app.py
```
Then open: `http://localhost:8501`

### Option 3 — Full Website + Backend (Recommended)

**Step 1:** Start the FastAPI backend
```bash
python server.py
# Server running at http://127.0.0.1:8000
```

**Step 2:** Open the frontend
```
Open audioshield-ai.html in your browser
```

The website will connect to the backend automatically.  
Upload any audio file in the Demo section to get a real prediction.

### Option 4 — API directly
```bash
curl -X POST http://127.0.0.1:8000/predict \
  -F "file=@your_audio.wav"
```

Response:
```json
{
  "status": "success",
  "verdict": "Real (Human)",
  "confidence": "94.23%",
  "probabilities": {
    "real": "94.23%",
    "deepfake": "5.77%"
  }
}
```

---

## Dataset

**Primary:** [Fake-or-Real Dataset](https://www.kaggle.com/datasets/mohammedabdeldayem/the-fake-or-real-dataset)  
Use the `train/` folder in the `LA norm` directory.

**Benchmark:** [ASVspoof 2019](https://www.asvspoof.org/index2019.html)  
Used for cross-dataset generalization testing.

---

## Tech Stack

| Component | Technology |
|---|---|
| Feature Extraction | Librosa, NumPy, SciPy |
| ML Model | LightGBM / Scikit-learn |
| Backend API | FastAPI + Uvicorn |
| Web Demo | Streamlit |
| Frontend | HTML + Three.js + GSAP |
| Serialization | Joblib |

---

*Built by Lakshay Mittal(25115085) for Problem Statement 2 — Deepfake Audio Detection
And I can't use all the audio files for training the model, because it was exceeding the memory limit, that's why i am using lesser amount of data*
