"""Controlled, read-only follow-up to the V5 participant/class diagnostic.

It uses the existing V5 embedding export.  No neural network is trained or
modified: the only fitted objects are diagnostic logistic-regression probes.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


ROOT = Path(r"C:\Offline Edge-AI Acoustic model")
MANIFEST = ROOT / "results" / "option_b" / "manifests" / "icbhi_mel_manifest.csv"
EMBEDDINGS = ROOT / "results" / "option_b" / "evaluation" / "v5_embedding_analysis" / "v5_embeddings.csv"
OUT = ROOT / "results" / "option_b" / "evaluation" / "v5_controlled_probes"
CLASSES = ["normal", "wheeze", "crackle", "wheeze_crackle"]
RNG = np.random.default_rng(20260822)


def load_data():
    manifest = pd.read_csv(MANIFEST)
    manifest["dataset_index"] = manifest.groupby("split").cumcount()
    manifest["participant_id"] = manifest["patient_id"].astype(str)
    manifest["class"] = manifest["acoustic_class"]
    manifest["protocol"] = manifest[["equipment", "chest_location", "acquisition_mode"]].astype(str).agg(" | ".join, axis=1)
    emb = pd.read_csv(EMBEDDINGS)
    emb["participant_id"] = emb["participant_id"].astype(str)
    feature_cols = [col for col in emb if col.startswith("embedding_")]
    key = ["split", "dataset_index", "participant_id", "class"]
    df = manifest.merge(emb[key + feature_cols], on=key, how="inner", validate="one_to_one")
    if len(df) != len(manifest):
        raise ValueError(f"Only {len(df)} of {len(manifest)} manifest rows matched embeddings")
    df["label"] = df["class"].map({name: index for index, name in enumerate(CLASSES)})
    return df, feature_cols


def protocol_matched_distances(df, features):
    """Compare only centroids sharing the exact equipment/location/mode stratum."""
    rows, coverage = [], []
    for split, sub in df.groupby("split", sort=False):
        centroids = sub.groupby(["protocol", "participant_id", "class"], as_index=False)[features].mean()
        same, different = [], []
        for protocol, block in centroids.groupby("protocol", sort=False):
            # Same class, different participant, within exactly the same protocol.
            for cls, group in block.groupby("class", sort=False):
                x = group[features].to_numpy()
                ids = group["participant_id"].to_numpy()
                for i in range(len(x)):
                    for j in range(i + 1, len(x)):
                        if ids[i] != ids[j]:
                            same.append((cls, protocol, float(np.linalg.norm(x[i] - x[j]))))
            # Different class, same participant, within exactly the same protocol.
            for participant, group in block.groupby("participant_id", sort=False):
                x = group[features].to_numpy()
                labels = group["class"].to_numpy()
                for i in range(len(x)):
                    for j in range(i + 1, len(x)):
                        if labels[i] != labels[j]:
                            different.append((f"{labels[i]}__{labels[j]}", protocol, float(np.linalg.norm(x[i] - x[j]))))
        same_df = pd.DataFrame(same, columns=["class_or_pair", "protocol", "distance"])
        diff_df = pd.DataFrame(different, columns=["class_or_pair", "protocol", "distance"])
        # Equal-weight each protocol/class or protocol/class-pair stratum, rather
        # than allowing heavily sampled participants to dominate a mean.
        same_balanced = same_df.groupby(["protocol", "class_or_pair"])["distance"].mean() if len(same_df) else pd.Series(dtype=float)
        diff_balanced = diff_df.groupby(["protocol", "class_or_pair"])["distance"].mean() if len(diff_df) else pd.Series(dtype=float)
        rows.append({
            "split": split,
            "participant_class_protocol_centroids": len(centroids),
            "same_class_pairs": len(same_df),
            "different_class_pairs": len(diff_df),
            "same_class_mean_equal_strata": same_balanced.mean(),
            "different_class_mean_equal_strata": diff_balanced.mean(),
            "ratio_same_over_different": same_balanced.mean() / diff_balanced.mean(),
            "protocols_with_same_class_pairs": same_df["protocol"].nunique(),
            "protocols_with_different_class_pairs": diff_df["protocol"].nunique(),
        })
        coverage.append({"split": split, "protocols_total": sub["protocol"].nunique(), "participants": sub["participant_id"].nunique()})
    return pd.DataFrame(rows), pd.DataFrame(coverage)


def make_recording_holdout(df):
    """Hold out whole recording IDs, preserving at least one recording in train."""
    train_ids, test_ids = [], []
    for _, group in df.groupby("participant_id", sort=False):
        recordings = group["recording_id"].drop_duplicates().to_numpy()
        if len(recordings) < 2:
            continue
        shuffled = RNG.permutation(recordings)
        n_test = max(1, int(round(0.30 * len(shuffled))))
        n_test = min(n_test, len(shuffled) - 1)
        test_ids.extend(shuffled[:n_test])
        train_ids.extend(shuffled[n_test:])
    return df[df["recording_id"].isin(train_ids)].copy(), df[df["recording_id"].isin(test_ids)].copy()


def fit_probe(x_train, y_train, x_test, y_test, class_weight=None):
    model = make_pipeline(
        StandardScaler(),
        LogisticRegression(max_iter=5000, C=1.0, class_weight=class_weight, random_state=20260822),
    )
    model.fit(x_train, y_train)
    pred = model.predict(x_test)
    return accuracy_score(y_test, pred), f1_score(y_test, pred, average="macro", labels=np.arange(4), zero_division=0), pred


def participant_identity_probe(df, features):
    train, test = make_recording_holdout(df[df["split"] == "train"])
    # Keep only identities represented in both partitions.
    shared = set(train.participant_id) & set(test.participant_id)
    train, test = train[train.participant_id.isin(shared)], test[test.participant_id.isin(shared)]
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000, C=1.0, random_state=20260822))
    model.fit(train[features], train["participant_id"])
    pred = model.predict(test[features])
    return pd.DataFrame([{
        "probe": "participant_identity_from_v5_embedding",
        "split_source": "ICBHI train; whole recording-id holdout within participant",
        "train_recordings": train.recording_id.nunique(), "test_recordings": test.recording_id.nunique(),
        "participants": len(shared), "test_cycles": len(test),
        "accuracy": accuracy_score(test.participant_id, pred),
        "chance_accuracy": 1 / len(shared),
    }])


def group_class_probe(df, features):
    sub = df[df["split"] == "train"].copy()
    x, y, groups = sub[features].to_numpy(), sub["label"].to_numpy(), sub["participant_id"].to_numpy()
    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=20260822)
    rows = []
    for fold, (tr, te) in enumerate(cv.split(x, y, groups), start=1):
        accuracy, macro, _ = fit_probe(x[tr], y[tr], x[te], y[te], class_weight="balanced")
        rows.append({"probe": "four_class_participant_disjoint_linear_probe", "fold": fold, "test_participants": len(set(groups[te])), "test_cycles": len(te), "accuracy": accuracy, "macro_f1": macro})
    return pd.DataFrame(rows)


def official_split_class_probe(df, features):
    """Train only on official ICBHI train, then score untouched official splits."""
    train = df[df["split"] == "train"]
    rows = []
    for target_split in ["validation", "test"]:
        target = df[df["split"] == target_split]
        accuracy, macro, _ = fit_probe(
            train[features].to_numpy(), train.label.to_numpy(),
            target[features].to_numpy(), target.label.to_numpy(),
            class_weight="balanced",
        )
        rows.append({
            "probe": "four_class_linear_probe_official_train_to_held_out_split",
            "target_split": target_split,
            "train_participants": train.participant_id.nunique(),
            "target_participants": target.participant_id.nunique(),
            "target_cycles": len(target), "accuracy": accuracy, "macro_f1": macro,
        })
    return pd.DataFrame(rows)


def within_participant_residual_probe(df, features):
    """Diagnostic only: tests class signal after centering by training recordings.

    Because test participants are also seen during this probe, it is not an
    unseen-participant performance estimate and must not be used as one.
    """
    train, test = make_recording_holdout(df[df["split"] == "train"])
    shared = set(train.participant_id) & set(test.participant_id)
    train, test = train[train.participant_id.isin(shared)].copy(), test[test.participant_id.isin(shared)].copy()
    means = train.groupby("participant_id")[features].mean()
    train_x = train[features].to_numpy() - means.loc[train.participant_id].to_numpy()
    test_x = test[features].to_numpy() - means.loc[test.participant_id].to_numpy()
    accuracy, macro, _ = fit_probe(train_x, train.label.to_numpy(), test_x, test.label.to_numpy(), class_weight="balanced")
    return pd.DataFrame([{
        "probe": "within_participant_class_probe_after_training_mean_centering",
        "scope": "seen-participant recording holdout; diagnostic, not unseen-participant generalisation",
        "participants": len(shared), "test_cycles": len(test), "accuracy": accuracy, "macro_f1": macro,
    }])


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    df, features = load_data()
    controlled, coverage = protocol_matched_distances(df, features)
    identity = participant_identity_probe(df, features)
    group_class = group_class_probe(df, features)
    official_class = official_split_class_probe(df, features)
    residual = within_participant_residual_probe(df, features)
    controlled.to_csv(OUT / "protocol_matched_distance_summary.csv", index=False)
    coverage.to_csv(OUT / "protocol_matched_coverage.csv", index=False)
    identity.to_csv(OUT / "participant_identity_probe.csv", index=False)
    group_class.to_csv(OUT / "participant_disjoint_class_probe_folds.csv", index=False)
    official_class.to_csv(OUT / "official_split_class_probe.csv", index=False)
    residual.to_csv(OUT / "within_participant_residual_class_probe.csv", index=False)
    print("Protocol-matched distance summary:\n", controlled.to_string(index=False))
    print("\nParticipant identity probe:\n", identity.to_string(index=False))
    print("\nParticipant-disjoint class probe (mean):\n", group_class[["accuracy", "macro_f1"]].mean().to_string())
    print("\nOfficial held-out-split class probe:\n", official_class.to_string(index=False))
    print("\nWithin-participant residual class probe:\n", residual.to_string(index=False))
    print(f"\nSaved to {OUT}")


if __name__ == "__main__":
    main()
