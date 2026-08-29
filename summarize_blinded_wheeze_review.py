"""Validate a completed blinded wheeze review, then join it to the hidden key.

Run only after an independent reviewer has completed every row.  The script
refuses partial or invalid reviews so outcome labels are not revealed early.
"""

from pathlib import Path
import sys

import pandas as pd


ROOT = Path(r"C:\Offline Edge-AI Acoustic model")
OUT = ROOT / "results" / "option_b" / "evaluation" / "v5_wheeze_quality_audit"
PACKAGE = OUT / "reviewer_package"
COMPLETED = PACKAGE / "completed_blinded_audio_review_form.csv"
KEY = OUT / "blinded_review_key_do_not_share_with_reviewer.csv"
VALID = {"clear_wheeze", "subtle_wheeze", "ambiguous_or_no_audible_wheeze", "unusable_audio"}


def fail(message):
    raise ValueError(message)


def validate(review, key):
    required = {"blind_id", "reviewer_wheeze_assessment", "reviewer_confidence_0_to_3"}
    missing = required - set(review.columns)
    if missing:
        fail(f"Completed form is missing columns: {sorted(missing)}")
    if review.blind_id.duplicated().any():
        fail("Completed form has duplicate blind_id values.")
    if set(review.blind_id) != set(key.blind_id):
        fail("Completed form must contain exactly the same 12 blind_id values as the review key.")
    assessment = review.reviewer_wheeze_assessment.fillna("").astype(str).str.strip()
    invalid = sorted(set(assessment) - VALID)
    if invalid:
        fail(f"Each assessment must be one of {sorted(VALID)}. Invalid values: {invalid}")
    confidence = pd.to_numeric(review.reviewer_confidence_0_to_3, errors="coerce")
    if confidence.isna().any() or (~confidence.isin([0, 1, 2, 3])).any():
        fail("Every reviewer_confidence_0_to_3 value must be an integer from 0 to 3.")
    review = review.copy()
    review["reviewer_confidence_0_to_3"] = confidence.astype(int)
    return review


def main():
    if not COMPLETED.exists():
        print("No completed review found.")
        print(f"Save the fully completed form as:\n{COMPLETED}")
        sys.exit(1)
    review = pd.read_csv(COMPLETED)
    key = pd.read_csv(KEY)
    review = validate(review, key)
    unblinded = review.merge(key, on="blind_id", how="inner", validate="one_to_one")
    unblinded["reviewer_detected_wheeze"] = unblinded.reviewer_wheeze_assessment.isin(["clear_wheeze", "subtle_wheeze"])
    unblinded["v5_detected_wheeze"] = unblinded.v5_outcome.eq("true_positive_wheeze")
    unblinded["reviewer_v5_agree"] = unblinded.reviewer_detected_wheeze.eq(unblinded.v5_detected_wheeze)
    pair_summary = unblinded.groupby("pair_number", as_index=False).agg(
        reviewer_assessments=("reviewer_wheeze_assessment", lambda x: " | ".join(x)),
        v5_outcomes=("v5_outcome", lambda x: " | ".join(x)),
        reviewer_detected_count=("reviewer_detected_wheeze", "sum"),
    )
    unblinded.to_csv(OUT / "unblinded_audio_review_results.csv", index=False)
    pair_summary.to_csv(OUT / "unblinded_audio_review_pair_summary.csv", index=False)
    print("Review validation passed; unblinded summaries were saved.")
    print("\nReviewer assessments by V5 outcome:")
    print(pd.crosstab(unblinded.v5_outcome, unblinded.reviewer_wheeze_assessment).to_string())


if __name__ == "__main__":
    main()
