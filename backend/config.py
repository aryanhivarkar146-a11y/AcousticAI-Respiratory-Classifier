"""
backend/config.py
=================

Centralized configuration for the production backend service.
Loads locked ML settings from v5_config.json if available.
"""

from pathlib import Path
import json

# Project root path
BASE_DIR = Path(__file__).resolve().parent.parent

# Config JSON path
CONFIG_JSON_PATH = BASE_DIR / "results" / "option_b" / "v5_config.json"

# Checkpoint path
DEFAULT_CHECKPOINT_PATH = BASE_DIR / "results" / "option_b" / "checkpoints" / "option_b_v5_best.pt"

# Model metadata
MODEL_VERSION = "option_b_v5"
MODEL_NAME = "V5 Respiratory Acoustic Classifier"
MODEL_DESCRIPTION = "4-class ICBHI respiratory sound classification (normal, wheeze, crackle, wheeze_crackle)"

# Classes
CLASS_NAMES = ["normal", "wheeze", "crackle", "wheeze_crackle"]

# Preprocessing parameters (strictly locked to match prepare_icbhi_mels.py)
TARGET_SAMPLE_RATE = 16000
TARGET_SECONDS = 3.0
TARGET_SAMPLES = int(TARGET_SAMPLE_RATE * TARGET_SECONDS)  # 48,000

N_MELS = 128
N_FFT = 1024
HOP_LENGTH = 256
FMIN = 20
FMAX = 8000
POWER = 2.0
DB_REF = "max"
EXPECTED_MEL_SHAPE = (128, 188)

# Gating / Audio Validation Thresholds
MIN_AUDIO_DURATION_SEC = 0.5
MIN_SIGNAL_RMS_ENERGY = 0.001
MIN_VOICED_FRAME_RATIO = 0.05

# Load JSON config if present
if CONFIG_JSON_PATH.exists():
    try:
        with open(CONFIG_JSON_PATH, "r", encoding="utf-8") as f:
            v5_meta = json.load(f)
            prep = v5_meta.get("preprocessing", {})
            TARGET_SAMPLE_RATE = prep.get("sample_rate", TARGET_SAMPLE_RATE)
            TARGET_SECONDS = prep.get("target_seconds", TARGET_SECONDS)
            TARGET_SAMPLES = prep.get("target_samples", TARGET_SAMPLES)
            N_MELS = prep.get("n_mels", N_MELS)
            N_FFT = prep.get("n_fft", N_FFT)
            HOP_LENGTH = prep.get("hop_length", HOP_LENGTH)
            FMIN = prep.get("fmin", FMIN)
            FMAX = prep.get("fmax", FMAX)
    except Exception as err:
        print(f"[backend.config] Warning: Failed to parse {CONFIG_JSON_PATH}: {err}")

PREPROCESSING = {
    "sample_rate": TARGET_SAMPLE_RATE,
    "target_seconds": TARGET_SECONDS,
    "target_samples": TARGET_SAMPLES,
    "n_fft": N_FFT,
    "hop_length": HOP_LENGTH,
    "n_mels": N_MELS,
    "fmin": FMIN,
    "fmax": FMAX,
    "power": POWER,
    "db_ref": DB_REF,
    "normalization": "per_sample_zscore",
    "output_shape": list(EXPECTED_MEL_SHAPE),
    "tensor_shape": [1, 1, 128, 188],
}
