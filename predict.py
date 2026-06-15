

import os
import argparse
import numpy as np
import librosa
import joblib
from scipy.fftpack import dct

# Configuration parameters mapping exactly to the training phase
SAMPLE_RATE  = 16_000          
DURATION_SEC = 4.0             
N_SAMPLES    = int(SAMPLE_RATE * DURATION_SEC)   
N_FILTER     = 70              
N_LFCC       = 60              
HOP_LENGTH   = 160             
WIN_LENGTH   = 400             
N_FFT        = 512             

def load_and_normalise(filepath):
    waveform, _ = librosa.load(filepath, sr=SAMPLE_RATE, mono=True)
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

def main():
    parser = argparse.ArgumentParser(description="Inference CLI script for Deepfake Audio Detection")
    parser.add_argument("--input", type=str, required=True, help="Path to the audio file (.wav / .mp3 / .flac)")
    parser.add_argument("--model_dir", type=str, default="./outputs", help="Directory where model and scaler are saved")
    args = parser.parse_args()

    model_path = os.path.join(args.model_dir, "baseline_model.pkl")
    scaler_path = os.path.join(args.model_dir, "scaler.pkl")

    if not os.path.exists(model_path) or not os.path.exists(scaler_path):
        print(f"Error: Trained model assets not found in {args.model_dir}. Run training first.")
        return

    # Load artifacts
    model = joblib.load(model_path)
    scaler = joblib.load(scaler_path)

    print(f"\nProcessing audio sample: {os.path.basename(args.input)}...")
    
    # Run pipeline
    waveform = load_and_normalise(args.input)
    features = extract_lfcc(waveform).reshape(1, -1)
    scaled_features = scaler.transform(features)

    # Predict
    prediction_class = model.predict(scaled_features)[0]
    probabilities = model.predict_proba(scaled_features)[0]

    # Map directly to your naming structure
    label_mapping = {0: "Real (Human Voice)", 1: "Deepfake (AI-Generated)"}
    result = label_mapping[prediction_class]
    confidence = probabilities[prediction_class] * 100

    print("=" * 50)
    print(f"PREDICTION : {result}")
    print(f"CONFIDENCE : {confidence:.2f}%")
    print("=" * 50)

if __name__ == "__main__":
    main()