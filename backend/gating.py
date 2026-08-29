"""
backend/gating.py
=================

Stage-1 Audio Validity / Respiratory Event Gate (Prototype Heuristic).

Validates audio energy and activity ratio prior to feeding to ML inference.

NOTE: This is a pre-screening heuristic quality gate and NOT a medically
validated cough/respiratory detector.
"""

from typing import Dict, Any, Tuple
import numpy as np

from backend.config import (
    MIN_AUDIO_DURATION_SEC,
    MIN_SIGNAL_RMS_ENERGY,
    MIN_VOICED_FRAME_RATIO,
)


def evaluate_audio_gating(
    audio: np.ndarray,
    sample_rate: int = 16000
) -> Tuple[bool, str, Dict[str, Any]]:
    """
    Evaluates basic acoustic quality criteria:
      1. Minimum duration
      2. Signal RMS energy
      3. Active frame ratio
      
    Returns:
        passed (bool): Whether audio meets minimum quality threshold.
        reason (str): Explanatory status message.
        metrics (dict): Acoustic metrics computed.
    """
    duration_sec = len(audio) / float(sample_rate) if sample_rate > 0 else 0.0

    if duration_sec < MIN_AUDIO_DURATION_SEC:
        metrics = {"duration_sec": duration_sec}
        return False, f"Audio duration too short ({duration_sec:.2f}s < {MIN_AUDIO_DURATION_SEC}s)", metrics

    # 1. Compute RMS energy
    rms_energy = float(np.sqrt(np.mean(audio ** 2)))

    # 2. Compute active frame ratio (energy above noise floor)
    frame_len = int(0.025 * sample_rate)  # 25ms frame
    hop_len = int(0.010 * sample_rate)    # 10ms hop
    
    if len(audio) >= frame_len:
        frames = np.array([
            audio[i : i + frame_len]
            for i in range(0, len(audio) - frame_len, hop_len)
        ])
        frame_rms = np.sqrt(np.mean(frames ** 2, axis=1))
        active_frames = np.sum(frame_rms > (MIN_SIGNAL_RMS_ENERGY * 0.5))
        active_ratio = float(active_frames / len(frame_rms)) if len(frame_rms) > 0 else 0.0
    else:
        active_ratio = 1.0 if rms_energy > MIN_SIGNAL_RMS_ENERGY else 0.0

    metrics = {
        "duration_sec": round(duration_sec, 3),
        "rms_energy": round(rms_energy, 6),
        "active_ratio": round(active_ratio, 4),
    }

    if rms_energy < MIN_SIGNAL_RMS_ENERGY:
        return False, f"Audio signal energy too low (RMS {rms_energy:.6f} < {MIN_SIGNAL_RMS_ENERGY})", metrics

    if active_ratio < MIN_VOICED_FRAME_RATIO:
        return False, f"Insufficient audio activity detected (active ratio {active_ratio:.4f} < {MIN_VOICED_FRAME_RATIO})", metrics

    return True, "Audio quality passed Stage-1 gating", metrics
