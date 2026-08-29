"""
backend/schemas.py
==================

Pydantic schemas defining clean API contracts for the frontend.
"""

from typing import Dict, List, Optional, Any
from pydantic import BaseModel, Field


class GatingResultSchema(BaseModel):
    passed: bool = Field(..., description="Whether audio passed Stage-1 quality gate")
    reason: str = Field(..., description="Status or failure explanation")
    metrics: Dict[str, Any] = Field(default_factory=dict, description="Acoustic gate metrics")


class SymptomInputSchema(BaseModel):
    fever: Optional[bool] = Field(False, description="Presence of fever or elevated temperature")
    shortness_of_breath: Optional[bool] = Field(False, description="Difficulty breathing or dyspnea")
    chest_pain: Optional[bool] = Field(False, description="Chest pain or tightness")
    fatigue: Optional[bool] = Field(False, description="Severe fatigue, weakness, or body aches")
    night_sweats: Optional[bool] = Field(False, description="Chills or night sweats")
    stridor_wheezing: Optional[bool] = Field(False, description="Patient-observed audible wheezing")
    cough_type: Optional[str] = Field("none", description="Cough type: 'none', 'dry', or 'wet'")
    cough_frequency: Optional[str] = Field("none", description="Cough frequency: 'none', 'occasional', 'frequent', 'constant'")
    smoking_history: Optional[str] = Field("never", description="Smoking/vaping history: 'never', 'former', 'active'")
    has_asthma_copd: Optional[bool] = Field(False, description="Pre-existing asthma, COPD, or chronic lung condition")
    has_heart_disease: Optional[bool] = Field(False, description="Pre-existing heart disease or cardiac history")
    symptom_duration_days: Optional[int] = Field(0, description="Duration of symptoms in days")
    age: Optional[int] = Field(None, description="Patient age in years")


class PredictionResponseSchema(BaseModel):
    accepted: bool = Field(..., description="Whether audio passed gating and was processed")
    gating: GatingResultSchema = Field(..., description="Stage-1 audio gating evaluation")
    predicted_class: Optional[str] = Field(None, description="Predicted class: normal, wheeze, crackle, wheeze_crackle")
    confidence: Optional[float] = Field(None, description="Confidence score for top class [0.0 - 1.0]")
    class_probabilities: Optional[Dict[str, float]] = Field(None, description="Softmax probabilities for all 4 classes")
    risk_level: Optional[str] = Field(None, description="Non-diagnostic risk level: LOW, MODERATE, ELEVATED")
    advisory: Optional[str] = Field(None, description="Rule-based non-diagnostic advisory guidance")
    triage_flags: List[str] = Field(default_factory=list, description="Clinical/acoustic flags triggered")
    processing_time_ms: float = Field(..., description="Total pipeline latency in milliseconds")
    model_version: str = Field(..., description="Version identifier of active ML model")
    disclaimer: str = Field(
        "NON-DIAGNOSTIC ADVISORY: This tool is for pre-screening purposes only and does not provide a medical diagnosis.",
        description="Mandatory medical disclaimer"
    )


class HealthResponseSchema(BaseModel):
    status: str = Field("ok", description="Service health status")
    model_loaded: bool = Field(..., description="Whether real PyTorch model is loaded in memory")
    model_version: str = Field(..., description="Active model version identifier")
    device: str = Field(..., description="Compute device: cuda or cpu")


class ModelInfoResponseSchema(BaseModel):
    name: str
    version: str
    description: str
    architecture: str
    classes: List[str]
    parameters: int
    checkpoint_path: str
    preprocessing: Dict[str, Any]
