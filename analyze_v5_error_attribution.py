"""Read-only error-attribution summary for existing V5 test predictions.

This script joins the saved V5 test-record predictions to the immutable ICBHI
manifest.  It reports associations, not causal attributions: metadata groups
may differ in their class mix and participant composition.
"""

from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(r"C:\Offline Edge-AI Acoustic model")
MANIFEST = ROOT / "results" / "option_b" / "manifests" / "icbhi_mel_manifest.csv"
PREDICTIONS = ROOT / "results" / "option_b" / "evaluation" / "v5_participant_analysis" / "v5_record_level_predictions.csv"
OUT = ROOT / "results" / "option_b" / "evaluation" / "v5_error_attribution"
METADATA = ["equipment", "chest_location", "acquisition_mode"]
CLASS_ORDER = ["normal", "wheeze", "crackle", "wheeze_crackle"]


def wilson_interval(successes, total, z=1.96):
    if total == 0:
        return np.nan, np.nan
    p = successes / total
    denom = 1 + z ** 2 / total
    centre = (p + z ** 2 / (2 * total)) / denom
    half = z * np.sqrt((p * (1 - p) + z ** 2 / (4 * total)) / total) / denom
    return centre - half, centre + half


def summarise(frame, group_columns):
    rows = []
    for keys, group in frame.groupby(group_columns, dropna=False, sort=True):
        if not isinstance(keys, tuple):
            keys = (keys,)
        n = len(group)
        correct = int(group["correct"].sum())
        lower, upper = wilson_interval(correct, n)
        row = dict(zip(group_columns, keys))
        row.update({
            "cycles": n,
            "participants": group["participant_id"].nunique(),
            "recordings": group["recording_id"].nunique(),
            "correct_cycles": correct,
            "error_cycles": n - correct,
            "accuracy": correct / n,
            "error_rate": 1 - correct / n,
            "accuracy_wilson_95_low": lower,
            "accuracy_wilson_95_high": upper,
            "mean_confidence": group["confidence"].mean(),
        })
        rows.append(row)
    return pd.DataFrame(rows)


def load_joined_data():
    manifest = pd.read_csv(MANIFEST)
    manifest = manifest[manifest["split"] == "test"].reset_index(drop=True)
    manifest["dataset_index"] = manifest.index
    manifest["participant_id"] = manifest["patient_id"].astype(str)
    pred = pd.read_csv(PREDICTIONS)
    pred["participant_id"] = pred["participant_id"].astype(str)
    joined = manifest.merge(pred, on=["dataset_index", "participant_id"], how="inner", validate="one_to_one")
    if len(joined) != len(manifest) or len(joined) != len(pred):
        raise ValueError(f"Prediction/manifest match failed: {len(joined)} joined, {len(manifest)} manifest, {len(pred)} predictions")
    if not (joined["acoustic_class"] == joined["actual_label"]).all():
        raise ValueError("Manifest classes do not agree with saved prediction labels")
    return joined


def participant_summary(joined):
    summary = summarise(joined, ["participant_id"])
    class_counts = pd.crosstab(joined["participant_id"], joined["actual_label"]).reindex(columns=CLASS_ORDER, fill_value=0)
    class_counts.columns = [f"true_{c}_cycles" for c in class_counts.columns]
    prediction_counts = pd.crosstab(joined["participant_id"], joined["predicted_label"]).reindex(columns=CLASS_ORDER, fill_value=0)
    prediction_counts.columns = [f"predicted_{c}_cycles" for c in prediction_counts.columns]
    prediction_rates = prediction_counts.div(prediction_counts.sum(axis=1), axis=0)
    prediction_rates.columns = [f"predicted_{c}_rate" for c in CLASS_ORDER]
    protocol_counts = joined.groupby("participant_id")[METADATA].nunique().rename(columns={c: f"unique_{c}" for c in METADATA})
    return (
        summary
        .merge(class_counts, left_on="participant_id", right_index=True)
        .merge(prediction_counts, left_on="participant_id", right_index=True)
        .merge(prediction_rates, left_on="participant_id", right_index=True)
        .merge(protocol_counts, left_on="participant_id", right_index=True)
    )


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    joined = load_joined_data()
    joined.to_csv(OUT / "v5_test_predictions_with_metadata.csv", index=False)

    overall = summarise(joined.assign(overall="all"), ["overall"])
    by_class = summarise(joined, ["actual_label"])
    confusion = summarise(joined, ["actual_label", "predicted_label"])
    participant = participant_summary(joined)
    overall.to_csv(OUT / "overall_error_summary.csv", index=False)
    by_class.to_csv(OUT / "error_by_true_class.csv", index=False)
    confusion.to_csv(OUT / "error_by_true_predicted_class.csv", index=False)
    confusion.to_csv(OUT / "true_class_by_predicted_class_with_confidence.csv", index=False)
    participant.to_csv(OUT / "error_by_participant.csv", index=False)

    metadata_summaries = []
    for column in METADATA:
        unstratified = summarise(joined, [column]).assign(metadata_field=column)
        stratified = summarise(joined, [column, "actual_label"]).assign(metadata_field=column)
        unstratified.to_csv(OUT / f"error_by_{column}.csv", index=False)
        stratified.to_csv(OUT / f"error_by_{column}_and_true_class.csv", index=False)
        metadata_summaries.extend([unstratified, stratified])
    pd.concat(metadata_summaries, ignore_index=True).to_csv(OUT / "all_metadata_error_summaries.csv", index=False)
    participant.to_csv(OUT / "participant_class_composition_and_prediction_distribution.csv", index=False)

    print("V5 TEST ERROR-ATTRIBUTION ANALYSIS")
    print("\nOverall:\n", overall.to_string(index=False))
    print("\nBy true class:\n", by_class.to_string(index=False))
    wheeze_to_normal = confusion[(confusion.actual_label == "wheeze") & (confusion.predicted_label == "normal")]
    print("\nWheeze-to-normal route:\n", wheeze_to_normal.to_string(index=False))
    print("\nHardest participants (minimum 10 cycles):\n", participant[participant.cycles >= 10].sort_values("error_rate", ascending=False).head(10)[["participant_id", "cycles", "error_rate", "mean_confidence"]].to_string(index=False))
    print(f"\nSaved CSV outputs to: {OUT}")


if __name__ == "__main__":
    main()
