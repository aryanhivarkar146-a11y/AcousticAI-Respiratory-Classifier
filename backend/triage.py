"""
backend/triage.py
=================

Rule-based non-diagnostic advisory and triage generator.

Combines ML acoustic classification, probability confidence, and optional
user symptom questionnaire inputs to produce clear guidance.

STRICT DISCLAIMER: This module does NOT provide medical diagnosis.
"""

from typing import Dict, Any, Optional, List


def generate_triage_advisory(
    predicted_class: str,
    confidence: float,
    probabilities: Dict[str, float],
    symptom_responses: Optional[Dict[str, Any]] = None
) -> Dict[str, Any]:
    """
    Generates rule-based non-diagnostic risk assessment and guidance.
    """
    symptoms = symptom_responses or {}
    
    # Extract symptoms
    has_fever = symptoms.get("fever", False)
    has_shortness_of_breath = symptoms.get("shortness_of_breath", False)
    has_chest_pain = symptoms.get("chest_pain", False)
    has_fatigue = symptoms.get("fatigue", False)
    has_night_sweats = symptoms.get("night_sweats", False)
    has_stridor = symptoms.get("stridor_wheezing", False)
    
    cough_type = symptoms.get("cough_type", "none")
    cough_freq = symptoms.get("cough_frequency", "none")
    smoking_history = symptoms.get("smoking_history", "never")
    has_asthma_copd = symptoms.get("has_asthma_copd", False)
    has_heart_disease = symptoms.get("has_heart_disease", False)
    duration_days = symptoms.get("symptom_duration_days", 0)
    age = symptoms.get("age", None)

    triage_flags: List[str] = []
    
    # Urgent Red Flags
    if has_shortness_of_breath:
        triage_flags.append("SHORTNESS_OF_BREATH")
    if has_chest_pain:
        triage_flags.append("CHEST_PAIN")

    # Systemic & Respiratory Flags
    if has_fever:
        triage_flags.append("FEVER_REPORTED")
    if has_night_sweats:
        triage_flags.append("NIGHT_SWEATS_CHILLS")
    if has_fatigue:
        triage_flags.append("SEVERE_FATIGUE")
    if has_stridor:
        triage_flags.append("AUDIBLE_WHEEZING_REPORTED")

    # Cough & History Flags
    if cough_type == "wet":
        triage_flags.append("PRODUCTIVE_WET_COUGH")
    elif cough_type == "dry":
        triage_flags.append("DRY_COUGH")
    
    if cough_freq in ("frequent", "constant"):
        triage_flags.append("FREQUENT_COUGH")

    if duration_days > 14:
        triage_flags.append("PROLONGED_SYMPTOMS")

    if has_asthma_copd:
        triage_flags.append("ASTHMA_COPD_HISTORY")
    if has_heart_disease:
        triage_flags.append("CARDIAC_HISTORY")
    if smoking_history == "active":
        triage_flags.append("ACTIVE_SMOKER")
    elif smoking_history == "former":
        triage_flags.append("FORMER_SMOKER")

    if age and age >= 65:
        triage_flags.append("SENIOR_AGE_FACTOR")

    # Acoustic flags
    if predicted_class == "wheeze":
        triage_flags.append("ACOUSTIC_WHEEZE_DETECTED")
    elif predicted_class == "crackle":
        triage_flags.append("ACOUSTIC_CRACKLE_DETECTED")
    elif predicted_class == "wheeze_crackle":
        triage_flags.append("ACOUSTIC_COMBINED_SOUNDS_DETECTED")

    # Determine risk level & advisory text
    is_high_risk_symptom = ("CHEST_PAIN" in triage_flags or "SHORTNESS_OF_BREATH" in triage_flags)
    is_systemic_symptom = (has_fever or has_night_sweats or duration_days > 7)
    is_acoustic_abnormal = predicted_class in ("wheeze", "crackle", "wheeze_crackle")

    if is_high_risk_symptom:
        risk_level = "ELEVATED"
        advisory = (
            "Urgent: Severe symptoms reported (shortness of breath or chest pain). "
            "Please seek immediate evaluation from a healthcare professional or emergency medical service."
        )
    elif is_acoustic_abnormal and (is_systemic_symptom or has_asthma_copd or has_heart_disease):
        risk_level = "ELEVATED"
        advisory = (
            f"Acoustic screening identified potential {predicted_class.replace('_', ' ')} sounds "
            "accompanied by systemic symptoms or underlying medical history. Prompt healthcare consultation is recommended."
        )
    elif is_acoustic_abnormal:
        risk_level = "MODERATE"
        advisory = (
            f"Acoustic screening detected a pattern consistent with {predicted_class.replace('_', ' ')}. "
            "Monitor symptoms closely and consult a healthcare provider if symptoms persist or worsen."
        )
    elif is_systemic_symptom or cough_freq in ("frequent", "constant") or duration_days > 5:
        risk_level = "MODERATE"
        advisory = (
            "Acoustic pattern is normal, but reported symptoms (fever, chills, or persistent cough) warrant ongoing monitoring. "
            "Consider consulting a medical professional if symptoms do not improve."
        )
    else:
        risk_level = "LOW"
        advisory = (
            "Acoustic screening pattern is consistent with normal breath sounds. "
            "Continue standard self-care and consult a doctor if new symptoms develop."
        )

    disclaimer = (
        "NON-DIAGNOSTIC ADVISORY: This edge AI screening tool provides non-diagnostic acoustic analysis "
        "and is not a substitute for professional medical advice, diagnosis, or treatment."
    )

    return {
        "risk_level": risk_level,
        "advisory": advisory,
        "triage_flags": triage_flags,
        "disclaimer": disclaimer,
    }
