"""
backend/audio_pipeline.py
==========================

Offline edge audio loading, windowing, Mel-spectrogram extraction,
and per-sample Z-score normalization.

EXACT REPLICA of training preprocessing in prepare_icbhi_mels.py.
"""

import io
from typing import Tuple, Union
import numpy as np
import librosa
import soundfile as sf
import torch

from backend.config import (
    TARGET_SAMPLE_RATE,
    TARGET_SAMPLES,
    N_MELS,
    N_FFT,
    HOP_LENGTH,
    FMIN,
    FMAX,
    EXPECTED_MEL_SHAPE,
)


def load_audio_bytes(audio_bytes: bytes) -> Tuple[np.ndarray, int]:
    """
    Load raw audio bytes into a 1D float32 numpy array resampled to TARGET_SAMPLE_RATE (16 kHz).
    Supports WAV, FLAC, OGG, MP3 formats via soundfile or librosa fallback.
    """
    try:
        # Fast path with soundfile
        buffer = io.BytesIO(audio_bytes)
        data, sr = sf.read(buffer, dtype="float32")
        if data.ndim > 1:
            data = np.mean(data, axis=1)  # Mono conversion
        if sr != TARGET_SAMPLE_RATE:
            data = librosa.resample(data, orig_sr=sr, target_sr=TARGET_SAMPLE_RATE)
        return data, TARGET_SAMPLE_RATE
    except Exception:
        # Fallback with librosa
        buffer = io.BytesIO(audio_bytes)
        data, sr = librosa.load(buffer, sr=TARGET_SAMPLE_RATE, mono=True)
        return data, TARGET_SAMPLE_RATE


def prepare_audio_window(audio: np.ndarray, target_samples: int = TARGET_SAMPLES) -> np.ndarray:
    """
    Center pad short audio with zero-padding or center crop long audio
    to exactly target_samples (48,000 samples = 3.0s @ 16kHz).
    
    Exact match to prepare_audio() in prepare_icbhi_mels.py.
    """
    current_samples = len(audio)

    if current_samples < target_samples:
        padding = target_samples - current_samples
        left = padding // 2
        right = padding - left
        audio = np.pad(audio, (left, right), mode="constant", constant_values=0.0)
    elif current_samples > target_samples:
        start = (current_samples - target_samples) // 2
        audio = audio[start : start + target_samples]

    return audio


def audio_to_mel(audio: np.ndarray, sample_rate: int = TARGET_SAMPLE_RATE) -> np.ndarray:
    """
    Convert 1D audio waveform into log-mel spectrogram in dB.
    
    Exact match to audio_to_mel() in prepare_icbhi_mels.py.
    """
    mel = librosa.feature.melspectrogram(
        y=audio,
        sr=sample_rate,
        n_fft=N_FFT,
        hop_length=HOP_LENGTH,
        n_mels=N_MELS,
        fmin=FMIN,
        fmax=FMAX,
        power=2.0,
    )

    mel_db = librosa.power_to_db(mel, ref=np.max)
    return mel_db.astype(np.float32)


def normalize_mel(mel: np.ndarray) -> np.ndarray:
    """
    Per-sample Z-score normalization.
    
    Exact match to prepare_icbhi_mels.py.
    """
    mean = mel.mean()
    std = mel.std()

    if std > 1e-6:
        mel = (mel - mean) / std
    else:
        mel = mel - mean

    return mel


def process_audio_to_tensor(audio_source: Union[bytes, np.ndarray, str]) -> Tuple[torch.Tensor, float]:
    """
    Complete preprocessing pipeline:
    audio input -> 16kHz resample -> 3s center pad/crop -> log-mel -> z-score norm -> torch.Tensor [1, 1, 128, 188]
    
    Returns:
        tensor: torch.Tensor of shape [1, 1, 128, 188]
        duration_seconds: original audio duration in seconds
    """
    if isinstance(audio_source, bytes):
        raw_audio, sr = load_audio_bytes(audio_source)
    elif isinstance(audio_source, str):
        raw_audio, sr = librosa.load(audio_source, sr=TARGET_SAMPLE_RATE, mono=True)
    elif isinstance(audio_source, np.ndarray):
        raw_audio = audio_source
        sr = TARGET_SAMPLE_RATE
    else:
        raise ValueError(f"Unsupported audio source type: {type(audio_source)}")

    duration_sec = len(raw_audio) / float(sr) if sr > 0 else 0.0

    # 1. Windowing (center pad/crop)
    windowed_audio = prepare_audio_window(raw_audio, TARGET_SAMPLES)

    # 2. Mel extraction
    mel_db = audio_to_mel(windowed_audio, TARGET_SAMPLE_RATE)

    # 3. Z-score normalization
    norm_mel = normalize_mel(mel_db)

    # Validate shape
    if norm_mel.shape != EXPECTED_MEL_SHAPE:
        raise ValueError(f"Extracted Mel shape {norm_mel.shape} does not match expected {EXPECTED_MEL_SHAPE}")

    # 4. Torch tensor formatting: [1, 1, 128, 188]
    tensor = torch.from_numpy(norm_mel).unsqueeze(0).unsqueeze(0)
    return tensor, duration_sec
