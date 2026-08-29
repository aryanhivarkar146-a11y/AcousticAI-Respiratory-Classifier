"""
backend/tests/test_backend.py
==============================

Deterministic local test suite for Edge-AI Backend API & ML inference pipeline.
"""

import sys
from pathlib import Path
import numpy as np
import torch
import pytest

# Add project root to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.config import (
    MODEL_VERSION,
    CLASS_NAMES,
    EXPECTED_MEL_SHAPE,
    TARGET_SAMPLE_RATE,
)
from backend.audio_pipeline import (
    prepare_audio_window,
    audio_to_mel,
    normalize_mel,
    process_audio_to_tensor,
)
from backend.models import V5Model
from backend.inference import load_v5_model, run_inference, get_device
from backend.gating import evaluate_audio_gating
from backend.triage import generate_triage_advisory
from backend.main import app
from fastapi.testclient import TestClient

client = TestClient(app)


def test_preprocessing_pipeline_shape():
    """Verify raw audio preprocessing outputs exact shape [1, 1, 128, 188]."""
    # 2 seconds of synthetic 440Hz sine wave @ 16kHz
    t = np.linspace(0, 2.0, int(16000 * 2.0), endpoint=False)
    audio = (0.5 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)

    tensor, duration_sec = process_audio_to_tensor(audio)

    assert tensor.shape == (1, 1, 128, 188), f"Expected (1, 1, 128, 188), got {tensor.shape}"
    assert tensor.dtype == torch.float32
    assert abs(duration_sec - 2.0) < 0.01
    assert not torch.isnan(tensor).any()
    assert not torch.isinf(tensor).any()


def test_v5_model_loading_and_forward():
    """Verify V5Model loads real checkpoint and produces 4-class logits."""
    model = load_v5_model()
    assert model is not None

    device = get_device()
    dummy_input = torch.randn(2, 1, 128, 188, device=device)
    with torch.no_grad():
        probs = model.get_probabilities(dummy_input)

    assert probs.shape == (2, 4)
    # Verify probabilities sum to ~1.0
    sum_probs = probs.sum(dim=1).cpu()
    assert torch.allclose(sum_probs, torch.tensor([1.0, 1.0]), atol=1e-5)


def test_stage1_gating():
    """Test stage-1 gating logic for silent vs active audio."""
    sample_rate = 16000
    
    # 1. Silent audio (should fail gating)
    silent_audio = np.zeros(sample_rate * 3, dtype=np.float32)
    passed_silent, reason_silent, metrics_silent = evaluate_audio_gating(silent_audio, sample_rate)
    assert passed_silent is False
    assert "low" in reason_silent.lower()

    # 2. Normal active audio (should pass gating)
    t = np.linspace(0, 3.0, sample_rate * 3, endpoint=False)
    active_audio = (0.3 * np.sin(2 * np.pi * 300 * t)).astype(np.float32)
    passed_active, reason_active, metrics_active = evaluate_audio_gating(active_audio, sample_rate)
    assert passed_active is True


def test_triage_advisory():
    """Test rule-based triage output for normal vs wheeze vs elevated symptoms."""
    # Low risk normal
    triage_normal = generate_triage_advisory("normal", 0.85, {"normal": 0.85, "wheeze": 0.05, "crackle": 0.05, "wheeze_crackle": 0.05})
    assert triage_normal["risk_level"] == "LOW"

    # Moderate risk wheeze
    triage_wheeze = generate_triage_advisory("wheeze", 0.70, {"normal": 0.10, "wheeze": 0.70, "crackle": 0.10, "wheeze_crackle": 0.10})
    assert triage_wheeze["risk_level"] == "MODERATE"
    assert "ACOUSTIC_WHEEZE_DETECTED" in triage_wheeze["triage_flags"]

    # Elevated risk with chest pain
    triage_severe = generate_triage_advisory("wheeze", 0.70, {}, {"chest_pain": True})
    assert triage_severe["risk_level"] == "ELEVATED"
    assert "CHEST_PAIN" in triage_severe["triage_flags"]


def test_api_health_endpoint():
    """Test GET /health API endpoint."""
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "ok"
    assert data["model_loaded"] is True
    assert data["model_version"] == MODEL_VERSION


def test_api_model_info_endpoint():
    """Test GET /model-info API endpoint."""
    response = client.get("/model-info")
    assert response.status_code == 200
    data = response.json()
    assert data["version"] == MODEL_VERSION
    assert len(data["classes"]) == 4
    assert data["classes"] == CLASS_NAMES


def test_api_predict_with_real_sample():
    """Test POST /predict with real sample WAV file test_sample.wav from workspace."""
    sample_path = PROJECT_ROOT / "test_sample.wav"
    assert sample_path.exists(), f"Missing test sample: {sample_path}"

    with open(sample_path, "rb") as f:
        response = client.post(
            "/predict",
            files={"file": ("test_sample.wav", f, "audio/wav")},
            data={"symptoms_json": '{"fever": false, "shortness_of_breath": false}'}
        )

    assert response.status_code == 200
    data = response.json()
    assert "accepted" in data
    assert data["model_version"] == MODEL_VERSION

    if data["accepted"]:
        assert data["predicted_class"] in CLASS_NAMES
        assert 0.0 <= data["confidence"] <= 1.0
        assert len(data["class_probabilities"]) == 4
        assert data["risk_level"] in ("LOW", "MODERATE", "ELEVATED")
        assert "disclaimer" in data


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
