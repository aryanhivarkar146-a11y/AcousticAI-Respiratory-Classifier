"""
backend/main.py
===============

FastAPI Application for Offline Edge-AI Respiratory Acoustic Classification.

Endpoints:
  - POST /predict    : Upload audio file for gating + V5 inference + triage
  - GET  /health     : System health & model status
  - GET  /model-info : Metadata regarding active ML checkpoint & preprocessing
"""

import time
import json
from pathlib import Path
from typing import Optional
from contextlib import asynccontextmanager

from fastapi import FastAPI, File, UploadFile, Form, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse

from backend.config import (
    MODEL_NAME,
    MODEL_VERSION,
    MODEL_DESCRIPTION,
    CLASS_NAMES,
    DEFAULT_CHECKPOINT_PATH,
    PREPROCESSING,
)

FRONTEND_DIR = Path(__file__).resolve().parent.parent / "frontend"
from backend.audio_pipeline import load_audio_bytes
from backend.gating import evaluate_audio_gating
from backend.inference import (
    load_v5_model,
    run_inference,
    is_model_loaded,
    get_device,
)
from backend.triage import generate_triage_advisory
from backend.schemas import (
    PredictionResponseSchema,
    HealthResponseSchema,
    ModelInfoResponseSchema,
    GatingResultSchema,
    SymptomInputSchema,
)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Eagerly load PyTorch V5 model into memory on startup."""
    print("[backend.main] Starting Edge-AI Backend Service...")
    try:
        load_v5_model()
        print("[backend.main] Startup complete - Model ready.")
    except Exception as e:
        print(f"[backend.main] Warning: Model pre-loading failed: {e}")
    yield
    print("[backend.main] Shutting down Edge-AI Backend Service.")


app = FastAPI(
    title=MODEL_NAME,
    version=MODEL_VERSION,
    description=MODEL_DESCRIPTION,
    lifespan=lifespan,
)

# Enable CORS for frontend integration (local offline origin support)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health", response_model=HealthResponseSchema, tags=["Health"])
async def health_check():
    """Health check endpoint confirming API and ML model availability."""
    return HealthResponseSchema(
        status="ok",
        model_loaded=is_model_loaded(),
        model_version=MODEL_VERSION,
        device=str(get_device()),
    )


@app.get("/model-info", response_model=ModelInfoResponseSchema, tags=["Model"])
async def model_info():
    """Returns detailed metadata about the active ML model and preprocessing contract."""
    model = load_v5_model()
    param_count = sum(p.numel() for p in model.parameters())

    return ModelInfoResponseSchema(
        name=MODEL_NAME,
        version=MODEL_VERSION,
        description=MODEL_DESCRIPTION,
        architecture="V5Model (BatchNorm2d + 4-class direct ICBHI head)",
        classes=CLASS_NAMES,
        parameters=param_count,
        checkpoint_path=str(DEFAULT_CHECKPOINT_PATH.resolve()),
        preprocessing={
            "sample_rate": 16000,
            "target_duration_sec": 3.0,
            "n_fft": 1024,
            "hop_length": 256,
            "n_mels": 128,
            "fmin": 20,
            "fmax": 8000,
            "normalization": "per_sample_zscore",
            "input_shape": [1, 1, 128, 188],
        },
    )


@app.post("/predict", response_model=PredictionResponseSchema, tags=["Inference"])
async def predict_respiratory_sound(
    file: UploadFile = File(..., description="Respiratory / cough audio file (WAV, FLAC, MP3, OGG)"),
    symptoms_json: Optional[str] = Form(
        None,
        description="Optional JSON string of symptom questionnaire e.g. {\"fever\": true, \"shortness_of_breath\": false}"
    ),
):
    """
    Main prediction endpoint:
      1. Receives audio recording
      2. Converts & evaluates Stage-1 quality gating
      3. If gating passes, executes V5 PyTorch inference
      4. Generates non-diagnostic advisory & triage risk level
      5. Returns structured response JSON
    """
    start_time = time.perf_counter()

    # Parse optional symptom JSON
    symptom_data = {}
    if symptoms_json:
        try:
            symptom_data = json.loads(symptoms_json)
        except Exception:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Invalid symptoms_json format. Must be valid JSON string."
            )

    # Read audio bytes
    try:
        audio_bytes = await file.read()
        if not audio_bytes or len(audio_bytes) < 100:
            raise ValueError("Audio file is empty or corrupted")
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Failed to read audio file: {str(e)}"
        )

    # 1. Decode audio for Stage-1 Gating
    try:
        raw_audio, sr = load_audio_bytes(audio_bytes)
    except Exception as e:
        elapsed_ms = (time.perf_counter() - start_time) * 1000.0
        gating_res = GatingResultSchema(
            passed=False,
            reason=f"Unsupported or corrupt audio file format: {str(e)}",
            metrics={}
        )
        return PredictionResponseSchema(
            accepted=False,
            gating=gating_res,
            processing_time_ms=round(elapsed_ms, 2),
            model_version=MODEL_VERSION,
        )

    # 2. Stage-1 Audio Gating
    passed_gate, gate_reason, gate_metrics = evaluate_audio_gating(raw_audio, sr)
    gating_schema = GatingResultSchema(
        passed=passed_gate,
        reason=gate_reason,
        metrics=gate_metrics,
    )

    if not passed_gate:
        elapsed_ms = (time.perf_counter() - start_time) * 1000.0
        return PredictionResponseSchema(
            accepted=False,
            gating=gating_schema,
            processing_time_ms=round(elapsed_ms, 2),
            model_version=MODEL_VERSION,
        )

    # 3. Real V5 Model Inference
    try:
        inf_result = run_inference(audio_bytes)
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"ML inference execution failed: {str(e)}"
        )

    # 4. Triage Advisory
    triage_info = generate_triage_advisory(
        predicted_class=inf_result["predicted_class"],
        confidence=inf_result["confidence"],
        probabilities=inf_result["class_probabilities"],
        symptom_responses=symptom_data,
    )

    elapsed_ms = (time.perf_counter() - start_time) * 1000.0

    return PredictionResponseSchema(
        accepted=True,
        gating=gating_schema,
        predicted_class=inf_result["predicted_class"],
        confidence=inf_result["confidence"],
        class_probabilities=inf_result["class_probabilities"],
        risk_level=triage_info["risk_level"],
        advisory=triage_info["advisory"],
        triage_flags=triage_info["triage_flags"],
        processing_time_ms=round(elapsed_ms, 2),
        model_version=MODEL_VERSION,
        disclaimer=triage_info["disclaimer"],
    )


# Mount frontend UI on root (serves index.html, style.css, app.js)
if FRONTEND_DIR.exists():
    app.mount("/", StaticFiles(directory=str(FRONTEND_DIR), html=True), name="frontend")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)

