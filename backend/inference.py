"""
backend/inference.py
====================

Model loading and inference manager for V5 ICBHI respiratory model.

Loads option_b_v5_best.pt checkpoint and runs real PyTorch inference.
NO MOCK INFERENCE PATH IS USED IN PRODUCTION.
"""

from pathlib import Path
from typing import Dict, Any, Optional
import torch

from backend.config import (
    DEFAULT_CHECKPOINT_PATH,
    MODEL_VERSION,
    CLASS_NAMES,
)
from backend.models import V5Model
from backend.audio_pipeline import process_audio_to_tensor

# Singleton model instance and compute device
_MODEL_INSTANCE: Optional[V5Model] = None
_COMPUTE_DEVICE: torch.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def get_device() -> torch.device:
    return _COMPUTE_DEVICE


def is_model_loaded() -> bool:
    return _MODEL_INSTANCE is not None


def load_v5_model(checkpoint_path: Optional[Path] = None) -> V5Model:
    """
    Loads and initializes V5 PyTorch model from checkpoint.
    Singleton loader pattern to ensure single memory allocation.
    """
    global _MODEL_INSTANCE, _COMPUTE_DEVICE

    if _MODEL_INSTANCE is not None:
        return _MODEL_INSTANCE

    ckpt_path = Path(checkpoint_path) if checkpoint_path else DEFAULT_CHECKPOINT_PATH

    if not ckpt_path.exists():
        raise FileNotFoundError(f"V5 model checkpoint not found at: {ckpt_path.resolve()}")

    model = V5Model()

    checkpoint = torch.load(ckpt_path, map_location=_COMPUTE_DEVICE, weights_only=False)
    state_dict = checkpoint["model_state_dict"] if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint else checkpoint

    model.load_state_dict(state_dict)
    model = model.to(_COMPUTE_DEVICE)
    model.eval()

    _MODEL_INSTANCE = model
    print(f"[backend.inference] V5 Model loaded successfully on {_COMPUTE_DEVICE} ({sum(p.numel() for p in model.parameters()):,} params)")
    return _MODEL_INSTANCE


def run_inference(audio_bytes: bytes) -> Dict[str, Any]:
    """
    Executes complete end-to-end model inference on audio bytes:
      1. Preprocesses audio to tensor [1, 1, 128, 188]
      2. Runs PyTorch model forward pass
      3. Computes softmax probabilities
      4. Selects argmax predicted class & confidence score
      
    Returns:
        dict with:
            predicted_class (str)
            confidence (float)
            class_probabilities (dict)
            duration_seconds (float)
    """
    model = load_v5_model()

    # 1. Preprocess audio
    tensor, duration_sec = process_audio_to_tensor(audio_bytes)
    tensor = tensor.to(_COMPUTE_DEVICE)

    # 2. Forward pass
    with torch.no_grad():
        probs_tensor = model.get_probabilities(tensor).cpu().squeeze(0)  # [4]

    probs = probs_tensor.numpy().tolist()

    # 3. Class probabilities mapping
    class_probs = {
        name: round(float(p), 6)
        for name, p in zip(CLASS_NAMES, probs)
    }

    # 4. Argmax top prediction
    top_idx = int(torch.argmax(probs_tensor).item())
    top_class = CLASS_NAMES[top_idx]
    top_conf = float(probs[top_idx])

    return {
        "predicted_class": top_class,
        "confidence": round(top_conf, 6),
        "class_probabilities": class_probs,
        "duration_seconds": round(duration_sec, 3),
    }
