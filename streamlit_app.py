"""
streamlit_app.py
================
Streamlit web interface for AudioShield AI — Deepfake Audio Detection.
Upload any .wav / .mp3 / .flac file and get an instant prediction.

Run with:
    streamlit run streamlit_app.py
"""

import io
import os
import time
import numpy as np
import librosa
import joblib
import streamlit as st
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use("Agg")
from scipy.fftpack import dct

# ─────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="AudioShield AI — Deepfake Detector",
    page_icon="🛡",
    layout="centered",
    initial_sidebar_state="collapsed",
)

# ─────────────────────────────────────────────
# CUSTOM CSS — dark cyberpunk theme
# ─────────────────────────────────────────────
st.markdown("""
<style>
  @import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@400;600;700&family=Space+Mono&display=swap');

  html, body, [class*="css"] {
    font-family: 'Space Grotesk', sans-serif;
    background-color: #020818;
    color: #e8f4f8;
  }
  .stApp { background: #020818; }

  /* Title */
  h1 { color: #00f5ff !important; text-shadow: 0 0 20px rgba(0,245,255,0.5); }
  h2, h3 { color: #e8f4f8 !important; }

  /* Upload box */
  .stFileUploader > div {
    border: 1px dashed rgba(0,245,255,0.4) !important;
    border-radius: 12px !important;
    background: rgba(4,15,36,0.7) !important;
  }

  /* Buttons */
  .stButton > button {
    background: linear-gradient(135deg, #00f5ff22, #7c3aed22) !important;
    border: 1px solid #00f5ff !important;
    color: #00f5ff !important;
    border-radius: 8px !important;
    font-family: 'Space Grotesk', sans-serif !important;
    font-weight: 600 !important;
    transition: all 0.3s !important;
  }
  .stButton > button:hover {
    background: rgba(0,245,255,0.15) !important;
    box-shadow: 0 0 20px rgba(0,245,255,0.3) !important;
  }

  /* Result cards */
  .result-genuine {
    background: rgba(0,255,136,0.08);
    border: 1px solid rgba(0,255,136,0.4);
    border-radius: 16px;
    padding: 2rem;
    text-align: center;
    box-shadow: 0 0 30px rgba(0,255,136,0.15);
  }
  .result-deepfake {
    background: rgba(255,51,102,0.08);
    border: 1px solid rgba(255,51,102,0.4);
    border-radius: 16px;
    padding: 2rem;
    text-align: center;
    box-shadow: 0 0 30px rgba(255,51,102,0.2);
  }
  .result-label-genuine { font-size: 2.2rem; font-weight: 700; color: #00ff88; }
  .result-label-deepfake { font-size: 2.2rem; font-weight: 700; color: #ff3366; }
  .confidence-text { font-size: 1rem; color: #8ba5be; margin-top: 0.5rem; font-family: 'Space Mono', monospace; }

  /* Metric boxes */
  .metric-box {
    background: rgba(4,15,36,0.7);
    border: 1px solid rgba(0,245,255,0.2);
    border-radius: 12px;
    padding: 1rem;
    text-align: center;
  }

  /* Footer */
  .footer { text-align: center; color: #4a6a7e; font-size: 0.78rem; margin-top: 3rem; padding-top: 1.5rem; border-top: 1px solid rgba(0,245,255,0.1); }
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────
# PIPELINE CONSTANTS (must match training)
# ─────────────────────────────────────────────
SAMPLE_RATE  = 16_000
DURATION_SEC = 4.0
N_SAMPLES    = int(SAMPLE_RATE * DURATION_SEC)
N_FILTER     = 70
N_LFCC       = 60
HOP_LENGTH   = 160
WIN_LENGTH   = 400
N_FFT        = 512

MODEL_PATH  = os.path.join("outputs", "baseline_model.pkl")
SCALER_PATH = os.path.join("outputs", "scaler.pkl")

# ─────────────────────────────────────────────
# LOAD MODEL (cached so it loads only once)
# ─────────────────────────────────────────────
@st.cache_resource
def load_model():
    model  = joblib.load(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)
    return model, scaler

# ─────────────────────────────────────────────
# FEATURE EXTRACTION
# ─────────────────────────────────────────────
def load_and_normalise(audio_bytes: bytes) -> np.ndarray:
    waveform, _ = librosa.load(io.BytesIO(audio_bytes), sr=SAMPLE_RATE, mono=True)
    if len(waveform) < N_SAMPLES:
        waveform = np.pad(waveform, (0, N_SAMPLES - len(waveform)), mode="constant")
    else:
        waveform = waveform[:N_SAMPLES]
    return waveform.astype(np.float32)

def _linear_filterbank(n_filters, n_fft, sr):
    freq_bins       = np.linspace(0, sr / 2, n_fft // 2 + 1)
    filter_centres  = np.linspace(0, sr / 2, n_filters + 2)
    filters         = np.zeros((n_filters, len(freq_bins)), dtype=np.float32)
    for m in range(1, n_filters + 1):
        fl, fc, fr = filter_centres[m-1], filter_centres[m], filter_centres[m+1]
        for k, f in enumerate(freq_bins):
            if fl <= f <= fc:
                filters[m-1, k] = (f - fl) / (fc - fl + 1e-8)
            elif fc < f <= fr:
                filters[m-1, k] = (fr - f) / (fr - fc + 1e-8)
    return filters

def extract_lfcc(waveform: np.ndarray) -> np.ndarray:
    stft        = librosa.stft(waveform, n_fft=N_FFT, hop_length=HOP_LENGTH, win_length=WIN_LENGTH)
    power_spec  = np.abs(stft) ** 2
    filterbank  = _linear_filterbank(N_FILTER, N_FFT, SAMPLE_RATE)
    log_energy  = np.log(filterbank @ power_spec + 1e-8)
    lfcc        = dct(log_energy, type=2, axis=0, norm="ortho")[:N_LFCC, :]
    delta       = librosa.feature.delta(lfcc, order=1)
    delta2      = librosa.feature.delta(lfcc, order=2)
    features    = np.vstack([lfcc, delta, delta2])
    return np.concatenate([features.mean(axis=1), features.std(axis=1)])

def plot_waveform(waveform: np.ndarray) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(8, 2))
    fig.patch.set_facecolor("#040f24")
    ax.set_facecolor("#040f24")
    time_axis = np.linspace(0, DURATION_SEC, len(waveform))
    ax.plot(time_axis, waveform, color="#00f5ff", linewidth=0.6, alpha=0.85)
    ax.fill_between(time_axis, waveform, alpha=0.15, color="#00f5ff")
    ax.set_xlabel("Time (s)", color="#8ba5be", fontsize=8)
    ax.set_ylabel("Amplitude", color="#8ba5be", fontsize=8)
    ax.tick_params(colors="#8ba5be", labelsize=7)
    for spine in ax.spines.values():
        spine.set_edgecolor("rgba(0,245,255,0.2)")
    ax.grid(True, color="rgba(255,255,255,0.04)", linewidth=0.5)
    fig.tight_layout()
    return fig

def plot_spectrogram(waveform: np.ndarray) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(8, 2.5))
    fig.patch.set_facecolor("#040f24")
    ax.set_facecolor("#040f24")
    S = librosa.feature.melspectrogram(y=waveform, sr=SAMPLE_RATE, n_mels=64)
    S_db = librosa.power_to_db(S, ref=np.max)
    img = librosa.display.specshow(S_db, sr=SAMPLE_RATE, hop_length=HOP_LENGTH,
                                   x_axis="time", y_axis="mel", ax=ax, cmap="magma")
    ax.set_xlabel("Time (s)", color="#8ba5be", fontsize=8)
    ax.set_ylabel("Mel Freq", color="#8ba5be", fontsize=8)
    ax.tick_params(colors="#8ba5be", labelsize=7)
    for spine in ax.spines.values():
        spine.set_edgecolor("rgba(0,245,255,0.2)")
    plt.colorbar(img, ax=ax, format="%+2.0f dB").ax.yaxis.set_tick_params(color="#8ba5be")
    fig.tight_layout()
    return fig

# ─────────────────────────────────────────────
# HEADER
# ─────────────────────────────────────────────
st.markdown("# 🛡 AudioShield AI")
st.markdown("#### Deepfake Audio Detection — *Can you trust what you hear?*")
st.markdown("---")

# ─────────────────────────────────────────────
# CHECK MODEL EXISTS
# ─────────────────────────────────────────────
if not os.path.exists(MODEL_PATH) or not os.path.exists(SCALER_PATH):
    st.error(f"⚠️ Model files not found in `./outputs/`. Make sure `baseline_model.pkl` and `scaler.pkl` are present.")
    st.stop()

model, scaler = load_model()

# ─────────────────────────────────────────────
# FILE UPLOAD
# ─────────────────────────────────────────────
st.markdown("### 🎙 Upload an Audio File")
st.caption("Supported formats: `.wav`, `.mp3`, `.flac` — Max 50 MB")

uploaded = st.file_uploader(
    label="Drop your audio file here",
    type=["wav", "mp3", "flac"],
    label_visibility="collapsed"
)

if uploaded is not None:
    audio_bytes = uploaded.read()

    # Play the uploaded audio
    st.audio(audio_bytes, format=f"audio/{uploaded.name.split('.')[-1]}")

    st.markdown("---")

    # Run prediction button
    if st.button("🔍 Analyze Audio", use_container_width=True):

        with st.spinner("Extracting features and running inference..."):
            start = time.time()
            waveform        = load_and_normalise(audio_bytes)
            features        = extract_lfcc(waveform).reshape(1, -1)
            scaled_features = scaler.transform(features)
            pred_class      = int(model.predict(scaled_features)[0])
            probs           = model.predict_proba(scaled_features)[0]
            latency_ms      = (time.time() - start) * 1000

        confidence = probs[pred_class] * 100
        prob_real  = probs[0] * 100
        prob_fake  = probs[1] * 100

        # ── RESULT CARD ──
        st.markdown("### 🧠 Prediction Result")

        if pred_class == 0:
            st.markdown(f"""
            <div class="result-genuine">
                <div class="result-label-genuine">✅ GENUINE — Human Voice</div>
                <div class="confidence-text">Confidence: {confidence:.2f}%</div>
            </div>
            """, unsafe_allow_html=True)
        else:
            st.markdown(f"""
            <div class="result-deepfake">
                <div class="result-label-deepfake">⚠️ DEEPFAKE — AI Generated</div>
                <div class="confidence-text">Confidence: {confidence:.2f}%</div>
            </div>
            """, unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)

        # ── PROBABILITY BARS ──
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("🟢 Genuine Prob.", f"{prob_real:.1f}%")
        with col2:
            st.metric("🔴 Deepfake Prob.", f"{prob_fake:.1f}%")
        with col3:
            st.metric("⚡ Latency", f"{latency_ms:.0f} ms")

        st.markdown("---")

        # ── VISUALIZATIONS ──
        st.markdown("### 📊 Audio Visualizations")

        tab1, tab2 = st.tabs(["🌊 Waveform", "🎨 Mel Spectrogram"])
        with tab1:
            st.pyplot(plot_waveform(waveform))
        with tab2:
            try:
                st.pyplot(plot_spectrogram(waveform))
            except Exception:
                st.info("Install `librosa[display]` for spectrogram visualization.")

        st.markdown("---")

        # ── RAW PROBABILITIES ──
        with st.expander("🔬 View Raw Probabilities"):
            st.markdown(f"""
            ```
            File       : {uploaded.name}
            Prediction : {"Real (Human Voice)" if pred_class == 0 else "Deepfake (AI-Generated)"}
            Confidence : {confidence:.2f}%
            ─────────────────────────────
            P(Genuine) : {prob_real:.4f}%
            P(Deepfake): {prob_fake:.4f}%
            Latency    : {latency_ms:.1f} ms
            ```
            """)

# ─────────────────────────────────────────────
# FOOTER
# ─────────────────────────────────────────────
st.markdown("""
<div class="footer">
    🛡 AudioShield AI &nbsp;·&nbsp; Built with LightGBM + LFCC Features &nbsp;·&nbsp;
    Accuracy: 97.9% &nbsp;·&nbsp; EER: 2.1%
</div>
""", unsafe_allow_html=True)
