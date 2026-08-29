"""Read-only analysis of V5 true-positive versus missed wheeze test cycles.

It compares existing test predictions (wheeze→wheeze vs wheeze→normal),
metadata, stored Mel descriptors, and distances to train embedding centroids.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(r"C:\Offline Edge-AI Acoustic model")
MANIFEST = ROOT / "results" / "option_b" / "manifests" / "icbhi_mel_manifest.csv"
PRED = ROOT / "results" / "option_b" / "evaluation" / "v5_participant_analysis" / "v5_record_level_predictions.csv"
EMB = ROOT / "results" / "option_b" / "evaluation" / "v5_embedding_analysis" / "v5_embeddings.csv"
OUT = ROOT / "results" / "option_b" / "evaluation" / "v5_wheeze_miss_analysis"
METADATA = ["participant_id", "equipment", "chest_location", "acquisition_mode", "recording_id"]


def load_data():
    manifest = pd.read_csv(MANIFEST)
    manifest["dataset_index"] = manifest.groupby("split").cumcount()
    manifest["participant_id"] = manifest["patient_id"].astype(str)
    emb = pd.read_csv(EMB)
    emb["participant_id"] = emb["participant_id"].astype(str)
    features = [c for c in emb if c.startswith("embedding_")]
    keys = ["split", "dataset_index", "participant_id"]
    full = manifest.merge(emb[keys + ["class"] + features], on=keys, how="inner", validate="one_to_one")
    if len(full) != len(manifest):
        raise ValueError("Embedding export did not match the full manifest")
    predictions = pd.read_csv(PRED)
    predictions["participant_id"] = predictions["participant_id"].astype(str)
    test = full[full.split == "test"].merge(predictions, on=["dataset_index", "participant_id"], how="inner", validate="one_to_one")
    if len(test) != len(predictions):
        raise ValueError("Saved test predictions did not match test manifest")
    return full, test, features


def mel_stats(path):
    mel = np.load(ROOT / path).astype(np.float64, copy=False)
    time_energy = mel.mean(axis=0)
    frequency_energy = mel.mean(axis=1)
    return {
        "mel_mean": mel.mean(), "mel_std": mel.std(),
        "mel_p05": np.percentile(mel, 5), "mel_p95": np.percentile(mel, 95),
        "temporal_energy_std": time_energy.std(),
        "spectral_energy_std": frequency_energy.std(),
        "temporal_difference": np.abs(np.diff(time_energy)).mean(),
    }


def summarise(frame, fields):
    return frame.groupby(fields, dropna=False).agg(
        cycles=("dataset_index", "size"),
        participants=("participant_id", "nunique"),
        recordings=("recording_id", "nunique"),
        mean_duration=("duration", "mean"), median_duration=("duration", "median"),
        mean_confidence=("confidence", "mean"),
        mean_distance_to_train_wheeze=("distance_to_train_wheeze_centroid", "mean"),
        mean_distance_to_train_normal=("distance_to_train_normal_centroid", "mean"),
        mean_mel_mean=("mel_mean", "mean"), mean_mel_std=("mel_std", "mean"),
        mean_temporal_difference=("temporal_difference", "mean"),
    ).reset_index()


def select_pairs(tp, fn, max_pairs=6):
    """Prefer same participant and exact protocol; use protocol-only only if needed."""
    pairs, used_tp, used_fn = [], set(), set()
    for match_fields, tier in [(["participant_id", "equipment", "chest_location", "acquisition_mode"], "same_participant_and_protocol"), (["equipment", "chest_location", "acquisition_mode"], "same_protocol")]:
        for _, miss in fn.sort_values("confidence", ascending=False).iterrows():
            if miss.dataset_index in used_fn or len(pairs) >= max_pairs:
                continue
            candidates = tp.copy()
            for field in match_fields:
                candidates = candidates[candidates[field] == miss[field]]
            candidates = candidates[~candidates.dataset_index.isin(used_tp)]
            if candidates.empty:
                continue
            # Closest duration among eligible correct wheezes.
            selected = candidates.iloc[(candidates.duration - miss.duration).abs().argmin()]
            pairs.append({
                "match_tier": tier, "fn_dataset_index": miss.dataset_index, "tp_dataset_index": selected.dataset_index,
                "fn_participant": miss.participant_id, "tp_participant": selected.participant_id,
                "fn_recording": miss.recording_id, "tp_recording": selected.recording_id,
                "fn_duration": miss.duration, "tp_duration": selected.duration,
            })
            used_fn.add(miss.dataset_index); used_tp.add(selected.dataset_index)
    return pd.DataFrame(pairs)


def render_pairs(pairs, records):
    if pairs.empty:
        return
    fig, axes = plt.subplots(len(pairs), 2, figsize=(12, 3.2 * len(pairs)), squeeze=False)
    indexed = records.set_index("dataset_index")
    for row_index, pair in pairs.reset_index(drop=True).iterrows():
        for axis, index, title in [
            (axes[row_index, 0], pair.tp_dataset_index, "True-positive wheeze"),
            (axes[row_index, 1], pair.fn_dataset_index, "Missed wheeze (predicted normal)"),
        ]:
            record = indexed.loc[index]
            mel = np.load(ROOT / record.mel_path)
            axis.imshow(mel, origin="lower", aspect="auto", cmap="magma")
            axis.set_title(f"{title} | p{record.participant_id} | {record.recording_id}\n{pair.match_tier}, duration {record.duration:.2f}s")
            axis.set_xlabel("time frames"); axis.set_ylabel("Mel bins")
    fig.tight_layout()
    fig.savefig(OUT / "matched_wheeze_tp_vs_fn_mels.png", dpi=160)
    plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    full, test, features = load_data()
    train = full[full.split == "train"]
    train_centroids = train.groupby("class")[features].mean()
    wheeze_centroid = train_centroids.loc["wheeze"].to_numpy()
    normal_centroid = train_centroids.loc["normal"].to_numpy()
    wheeze = test[(test.actual_label == "wheeze") & (test.predicted_label.isin(["wheeze", "normal"]))].copy()
    wheeze["outcome"] = np.where(wheeze.predicted_label == "wheeze", "true_positive_wheeze", "false_negative_wheeze_to_normal")
    x = wheeze[features].to_numpy()
    wheeze["distance_to_train_wheeze_centroid"] = np.linalg.norm(x - wheeze_centroid, axis=1)
    wheeze["distance_to_train_normal_centroid"] = np.linalg.norm(x - normal_centroid, axis=1)
    wheeze["closer_train_centroid"] = np.where(wheeze.distance_to_train_wheeze_centroid < wheeze.distance_to_train_normal_centroid, "wheeze", "normal")
    stats = pd.DataFrame([mel_stats(path) for path in wheeze.mel_path])
    wheeze = pd.concat([wheeze.reset_index(drop=True), stats], axis=1)
    tp = wheeze[wheeze.outcome == "true_positive_wheeze"].copy()
    fn = wheeze[wheeze.outcome == "false_negative_wheeze_to_normal"].copy()

    wheeze.to_csv(OUT / "wheeze_true_positive_and_missed_record_details.csv", index=False)
    summary = summarise(wheeze, ["outcome"])
    summary["fraction_closer_to_train_wheeze"] = summary.outcome.map(wheeze.groupby("outcome").closer_train_centroid.apply(lambda s: (s == "wheeze").mean()))
    summary.to_csv(OUT / "wheeze_tp_vs_fn_summary.csv", index=False)
    for field in METADATA[1:]:
        summarise(wheeze, ["outcome", field]).to_csv(OUT / f"wheeze_tp_vs_fn_by_{field}.csv", index=False)
    summarise(wheeze, ["outcome", "participant_id"]).to_csv(OUT / "wheeze_tp_vs_fn_by_participant.csv", index=False)
    duration = wheeze.groupby("outcome").duration.describe().reset_index()
    duration.to_csv(OUT / "wheeze_tp_vs_fn_duration_summary.csv", index=False)
    pairs = select_pairs(tp, fn)
    pairs.to_csv(OUT / "matched_mel_pair_selection.csv", index=False)
    render_pairs(pairs, wheeze)

    print("WHEEZE TRUE-POSITIVE VS FALSE-NEGATIVE ANALYSIS")
    print("\nSummary:\n", summary.to_string(index=False))
    print("\nOutcome by participant:\n", summarise(wheeze, ["outcome", "participant_id"]).to_string(index=False))
    print(f"\nMatched Mel pairs selected: {len(pairs)}")
    print(f"Saved to: {OUT}")


if __name__ == "__main__":
    main()
