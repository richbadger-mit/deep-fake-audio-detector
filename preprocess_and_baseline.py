

# ──────────────────────────────────────────────
# Imports
# ──────────────────────────────────────────────
import os
import argparse
import warnings
import numpy as np
import librosa
from pathlib import Path
from tqdm import tqdm

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    confusion_matrix,
    ConfusionMatrixDisplay,
    classification_report,
)
from scipy.interpolate import interp1d
from scipy.optimize import brentq

import matplotlib
matplotlib.use("Agg")          # headless-safe backend (no display needed)
import matplotlib.pyplot as plt

# Gracefully attempt to import LightGBM; fall back to Random Forest if absent
try:
    import lightgbm as lgb
    LGBM_AVAILABLE = True
except ImportError:
    LGBM_AVAILABLE = False
    warnings.warn(
        "LightGBM not found — falling back to Random Forest. "
        "Install with: pip install lightgbm"
    )

warnings.filterwarnings("ignore")   # suppress librosa/sklearn minor warnings


# ──────────────────────────────────────────────
# Constants  (tweak here, not scattered in code)
# ──────────────────────────────────────────────
SAMPLE_RATE    = 16_000          # target sample rate in Hz
DURATION_SEC   = 4.0             # fixed clip duration (seconds)
N_SAMPLES      = int(SAMPLE_RATE * DURATION_SEC)   # 64 000 samples per clip

# LFCC hyperparameters
N_FILTER       = 70              # number of linear filter-bank channels
N_LFCC         = 60              # number of cepstral coefficients to keep
HOP_LENGTH     = 160             # ~10 ms hop at 16 kHz
WIN_LENGTH     = 400             # ~25 ms window at 16 kHz
N_FFT          = 512             # FFT size

LABEL_MAP      = {"real": 0, "fake": 1}   # 0 = Genuine, 1 = Deepfake

RANDOM_STATE   = 42
TEST_SIZE      = 0.20            # 80 / 20 train–val split


# ──────────────────────────────────────────────
# 1. Audio loading & normalisation
# ──────────────────────────────────────────────
def load_and_normalise(filepath: str) -> np.ndarray:
    """
    Load an audio file, resample to SAMPLE_RATE, convert to mono,
    and pad / trim to exactly N_SAMPLES.

    Returns
    -------
    np.ndarray  shape (N_SAMPLES,)   float32, range ≈ [-1, 1]
    """
    # librosa handles most formats (wav, flac, mp3 …)
    waveform, _ = librosa.load(filepath, sr=SAMPLE_RATE, mono=True)

    # ── Pad with zeros if shorter than target duration ──
    if len(waveform) < N_SAMPLES:
        pad_width = N_SAMPLES - len(waveform)
        waveform = np.pad(waveform, (0, pad_width), mode="constant")

    # ── Trim to target duration if longer ──
    else:
        waveform = waveform[:N_SAMPLES]

    return waveform.astype(np.float32)


# ──────────────────────────────────────────────
# 2. LFCC feature extraction
# ──────────────────────────────────────────────
def _linear_filterbank(n_filters: int, n_fft: int, sr: int) -> np.ndarray:
    """
    Build a linear (not mel) triangular filter-bank matrix.

    Unlike Mel filter-banks (logarithmically spaced), LFCC uses linearly
    spaced filters, which makes it more **perspicacious** — i.e. keenly
    sensitive — to the fine-grained spectral artefacts introduced by
    neural vocoders.

  
    Returns
    -------
    np.ndarray  shape (n_filters, n_fft // 2 + 1)
    """
    freq_bins  = np.linspace(0, sr / 2, n_fft // 2 + 1)   # linear Hz axis
    filter_centres = np.linspace(0, sr / 2, n_filters + 2) # n_filters + edges

    filters = np.zeros((n_filters, len(freq_bins)), dtype=np.float32)

    for m in range(1, n_filters + 1):
        f_left   = filter_centres[m - 1]
        f_centre = filter_centres[m]
        f_right  = filter_centres[m + 1]

        # rising slope
        for k, f in enumerate(freq_bins):
            if f_left <= f <= f_centre:
                filters[m - 1, k] = (f - f_left) / (f_centre - f_left + 1e-8)
            elif f_centre < f <= f_right:
                filters[m - 1, k] = (f_right - f) / (f_right - f_centre + 1e-8)

    return filters


def extract_lfcc(waveform: np.ndarray) -> np.ndarray:
    """
    Compute LFCC features from a waveform.

    Pipeline
    --------
    1. STFT  →  power spectrogram
    2. Linear filter-bank  →  log energy per band
    3. DCT  →  cepstral coefficients
    4. Delta & delta-delta (velocity + acceleration) appended
    5. Aggregate: mean + std over time  →  fixed-length feature vector

    Returns
    -------
    np.ndarray  shape (N_LFCC * 3 * 2,)   e.g. 360-dim vector
                static + Δ + ΔΔ  ×  mean & std
    """
    # Step 1 — Short-Time Fourier Transform
    stft        = librosa.stft(waveform, n_fft=N_FFT,
                               hop_length=HOP_LENGTH, win_length=WIN_LENGTH)
    power_spec  = np.abs(stft) ** 2         # (n_fft//2+1, T)

    # Step 2 — Apply linear filter-bank
    filterbank  = _linear_filterbank(N_FILTER, N_FFT, SAMPLE_RATE)
    log_energy  = np.log(filterbank @ power_spec + 1e-8)   # (N_FILTER, T)

    # Step 3 — DCT to get cepstral coefficients
    from scipy.fftpack import dct
    lfcc = dct(log_energy, type=2, axis=0, norm="ortho")[:N_LFCC, :]   # (N_LFCC, T)

    # Step 4 — Deltas (captures temporal dynamics — crucial for deepfake cues)
    delta    = librosa.feature.delta(lfcc, order=1)
    delta2   = librosa.feature.delta(lfcc, order=2)
    features = np.vstack([lfcc, delta, delta2])             # (N_LFCC*3, T)

    # Step 5 — Temporal aggregation: mean + std → compact vector
    feat_mean = features.mean(axis=1)
    feat_std  = features.std(axis=1)

    return np.concatenate([feat_mean, feat_std])            # (N_LFCC*3*2,)


# ──────────────────────────────────────────────
# 3. Dataset builder
# ──────────────────────────────────────────────
AUDIO_EXTENSIONS = {".wav", ".flac", ".mp3", ".ogg"}

def build_dataset(data_root: str) -> tuple[np.ndarray, np.ndarray]:
    """
    Walk <data_root>/real and <data_root>/fake directories,
    load every audio file, extract LFCC features, and return
    a labelled feature matrix.

    Returns
    -------
    X : np.ndarray  shape (N, feature_dim)
    y : np.ndarray  shape (N,)   int  {0=Genuine, 1=Deepfake}
    """
    X, y = [], []

    for class_name, label in LABEL_MAP.items():
        class_dir = Path(data_root) / class_name
        if not class_dir.exists():
            raise FileNotFoundError(
                f"Expected directory not found: {class_dir}\n"
                f"Please verify your --data_root structure has 'real/' and 'fake/' subdirs."
            )

        audio_files = [
            p for p in class_dir.rglob("*") if p.suffix.lower() in AUDIO_EXTENSIONS
        ]
        print(f"  [{class_name.upper():>4}]  found {len(audio_files)} files")

        for fpath in tqdm(audio_files, desc=f"  Extracting {class_name}", unit="file"):
            try:
                waveform = load_and_normalise(str(fpath))
                feat     = extract_lfcc(waveform)
                X.append(feat)
                y.append(label)
            except Exception as exc:
                # Corrupted files are skipped without crashing the whole run
                warnings.warn(f"Skipping {fpath.name}: {exc}")

    return np.array(X, dtype=np.float32), np.array(y, dtype=np.int32)


# ──────────────────────────────────────────────
# 4. EER computation
# ──────────────────────────────────────────────
def compute_eer(y_true: np.ndarray, y_scores: np.ndarray) -> float:
    """
    Compute the Equal Error Rate (EER).

    EER is the operating point where False Acceptance Rate (FAR)
    equals False Rejection Rate (FRR).  A lower EER is unequivocally
    better — it means the detector is well-calibrated for both error types.

    
    Parameters
    ----------
    y_true   : ground-truth binary labels  {0=Genuine, 1=Deepfake}
    y_scores : predicted probability of being Deepfake (class=1)

    Returns
    -------
    float  EER in [0, 1]
    """
    from sklearn.metrics import roc_curve

    fpr, tpr, _ = roc_curve(y_true, y_scores, pos_label=1)
    fnr         = 1.0 - tpr          # False Negative Rate = 1 − TPR

    # Find the crossing point of FPR and FNR curves via Brent's root-finding
    eer = brentq(
        lambda thr: interp1d(fpr, fpr)(thr) - interp1d(fpr, fnr)(thr),
        fpr[0], fpr[-1]
    )
    return float(eer)


# ──────────────────────────────────────────────
# 5. Model training & evaluation
# ──────────────────────────────────────────────
def train_and_evaluate(X: np.ndarray, y: np.ndarray, output_dir: str) -> None:
    """
    Split data, scale features, train baseline model, compute all metrics,
    save confusion matrix plot, and print a full evaluation report.
    """
    print("\n── Splitting dataset ─────────────────────────────────────────")
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )
    print(f"   Train: {len(X_train)} samples | Val: {len(X_val)} samples")

    # ── Feature scaling (zero mean, unit variance) ──
    scaler  = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_val   = scaler.transform(X_val)

    # ── Choose model ──
    if LGBM_AVAILABLE:
        print("\n── Training LightGBM classifier ──────────────────────────────")
        model = lgb.LGBMClassifier(
            n_estimators=500,
            learning_rate=0.05,
            num_leaves=63,
            max_depth=-1,
            subsample=0.8,
            colsample_bytree=0.8,
            class_weight="balanced",   # handles class imbalance gracefully
            random_state=RANDOM_STATE,
            n_jobs=-1,
            verbose=-1,
        )
    else:
        print("\n── Training Random Forest classifier ─────────────────────────")
        model = RandomForestClassifier(
            n_estimators=300,
            max_depth=None,
            class_weight="balanced",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        )

    model.fit(X_train, y_train)

    # ── Predictions ──
    y_pred   = model.predict(X_val)
    y_scores = model.predict_proba(X_val)[:, 1]   # P(Deepfake)

    # ── Metrics ──
    acc     = accuracy_score(y_val, y_pred)
    f1      = f1_score(y_val, y_pred, average="binary")
    cm      = confusion_matrix(y_val, y_pred)
    eer     = compute_eer(y_val, y_scores)

    # Per-class accuracy
    genuine_acc  = cm[0, 0] / cm[0].sum()
    deepfake_acc = cm[1, 1] / cm[1].sum()

    # ── Print report ──
    print("\n╔══════════════════════════════════════════════════════════╗")
    print("║              EVALUATION REPORT — BASELINE               ║")
    print("╠══════════════════════════════════════════════════════════╣")
    print(f"║  Overall Accuracy    : {acc*100:6.2f}%   (target ≥ 80%)        ║")
    print(f"║  Equal Error Rate    : {eer*100:6.2f}%   (target ≤ 12%)        ║")
    print(f"║  F1 Score            : {f1*100:6.2f}%   (target ≥ 80%)        ║")
    print(f"║  Per-Class Acc (Real): {genuine_acc*100:6.2f}%   (target ≥ 75%)        ║")
    print(f"║  Per-Class Acc (Fake): {deepfake_acc*100:6.2f}%   (target ≥ 75%)        ║")
    print("╚══════════════════════════════════════════════════════════╝")

    print("\nDetailed Classification Report:")
    print(classification_report(y_val, y_pred, target_names=["Genuine", "Deepfake"]))

    # ── Threshold checks ──
    print("── Verification Thresholds ───────────────────────────────────")
    checks = {
        "Overall Accuracy ≥ 80%":    acc  >= 0.80,
        "EER ≤ 12%":                 eer  <= 0.12,
        "F1 Score ≥ 80%":            f1   >= 0.80,
        "Per-Class Acc Real ≥ 75%":  genuine_acc  >= 0.75,
        "Per-Class Acc Fake ≥ 75%":  deepfake_acc >= 0.75,
    }
    for check_name, passed in checks.items():
        status = "✅ PASS" if passed else "❌ FAIL"
        print(f"   {status}  {check_name}")

    # ── Confusion matrix plot ──
    os.makedirs(output_dir, exist_ok=True)
    fig, ax = plt.subplots(figsize=(6, 5))
    disp = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=["Genuine", "Deepfake"]
    )
    disp.plot(cmap="Blues", ax=ax, colorbar=False)
    ax.set_title(
        f"Confusion Matrix  |  Acc={acc*100:.1f}%  EER={eer*100:.1f}%",
        fontsize=11
    )
    plt.tight_layout()
    cm_path = os.path.join(output_dir, "confusion_matrix.png")
    plt.savefig(cm_path, dpi=150)
    plt.close()
    print(f"\n   Confusion matrix saved → {cm_path}")

    # ── Save model + scaler for later steps ──
    import joblib
    joblib.dump(model,  os.path.join(output_dir, "baseline_model.pkl"))
    joblib.dump(scaler, os.path.join(output_dir, "scaler.pkl"))
    print(f"   Model & scaler saved  → {output_dir}/")


# ──────────────────────────────────────────────
# 6. CLI entry-point
# ──────────────────────────────────────────────
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Deepfake Audio Detection — Preprocessing & Baseline"
    )
    parser.add_argument(
        "--data_root",
        type=str,
        required=True,
        help="Path to the dataset root containing 'real/' and 'fake/' subdirectories."
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="./outputs",
        help="Directory to save the model, scaler, and evaluation plots. (default: ./outputs)"
    )
    parser.add_argument(
        "--cache_features",
        action="store_true",
        help="Cache extracted features to a .npz file for faster re-runs."
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cache_path = os.path.join(args.output_dir, "features_cache.npz")

    # ── Feature extraction (or load from cache) ──
    if args.cache_features and os.path.exists(cache_path):
        print(f"\n── Loading cached features from {cache_path} ──")
        data = np.load(cache_path)
        X, y = data["X"], data["y"]
        print(f"   Loaded {len(X)} samples  |  feature dim: {X.shape[1]}")
    else:
        print("\n── Building dataset & extracting LFCC features ──────────────")
        X, y = build_dataset(args.data_root)
        print(f"\n   Done — {len(X)} samples  |  feature dim: {X.shape[1]}")
        print(f"   Class distribution — Genuine: {(y==0).sum()}  |  Deepfake: {(y==1).sum()}")

        if args.cache_features:
            os.makedirs(args.output_dir, exist_ok=True)
            np.savez_compressed(cache_path, X=X, y=y)
            print(f"   Features cached → {cache_path}")

    # ── Train & evaluate ──
    train_and_evaluate(X, y, args.output_dir)


if __name__ == "__main__":
    main()
