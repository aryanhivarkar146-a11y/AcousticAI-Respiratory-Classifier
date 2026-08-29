"""Diagnostic test of participant-versus-class structure in ICBHI.

This script is analysis-only.  It reads existing manifests, stored Mel arrays,
and the previously exported V5 embeddings; it does not train or change a model,
checkpoint, split, preprocessing pipeline, or production application.

The unit of comparison is a participant × class centroid.  Consequently each
participant/class combination has equal weight regardless of its number of
cycles.  For every split and representation it compares:

* different participants, same class; and
* same participant, different classes.

Distances are Euclidean after standardising each representation from TRAIN
samples only.  The Mel representation is a deterministic 4 × 4 average-pooled
version of the stored 128 × 188 Mel (32 × 47 = 1504 values), retaining the
stored Mel content while making pairwise analysis tractable.
"""

from pathlib import Path
from itertools import combinations

import numpy as np
import pandas as pd


ROOT = Path(r"C:\Offline Edge-AI Acoustic model")
MANIFEST = ROOT / "results" / "option_b" / "manifests" / "icbhi_mel_manifest.csv"
EMBEDDINGS = ROOT / "results" / "option_b" / "evaluation" / "v5_embedding_analysis" / "v5_embeddings.csv"
OUTPUT = ROOT / "results" / "option_b" / "evaluation" / "participant_class_structure"
CLASSES = ["normal", "wheeze", "crackle", "wheeze_crackle"]
RNG = np.random.default_rng(20260822)


def split_indexed_manifest():
    df = pd.read_csv(MANIFEST)
    df["dataset_index"] = df.groupby("split").cumcount()
    df["participant_id"] = df["patient_id"].astype(str)
    df["class"] = df["acoustic_class"]
    return df


def load_embedding_representation(manifest):
    emb = pd.read_csv(EMBEDDINGS)
    features = [c for c in emb.columns if c.startswith("embedding_")]
    key = ["split", "dataset_index", "participant_id", "class"]
    emb["participant_id"] = emb["participant_id"].astype(str)
    merged = manifest.merge(emb[key + features], on=key, how="inner", validate="one_to_one")
    if len(merged) != len(manifest):
        raise ValueError(f"Embedding/manifest match failed: {len(merged)} of {len(manifest)} rows matched")
    return merged, merged[features].to_numpy(np.float32), "v5_embedding"


def pooled_mel(mel):
    # 128×188 -> 32×47, with no learned or data-dependent operation.
    return mel.reshape(32, 4, 47, 4).mean(axis=(1, 3)).ravel()


def load_mel_representation(manifest):
    vectors = []
    for n, path in enumerate(manifest["mel_path"], start=1):
        vectors.append(pooled_mel(np.load(ROOT / path).astype(np.float32, copy=False)))
        if n % 1000 == 0 or n == len(manifest):
            print(f"Loaded pooled Mels: {n:,}/{len(manifest):,}")
    return manifest.copy(), np.vstack(vectors).astype(np.float32), "stored_mel_pooled_4x4"


def standardise_from_train(df, x):
    train = x[df["split"].to_numpy() == "train"]
    mean = train.mean(axis=0)
    std = train.std(axis=0)
    std[std < 1e-8] = 1.0
    return (x - mean) / std


def centroid_table(df, x):
    feature_names = [f"f{i}" for i in range(x.shape[1])]
    work = df[["split", "participant_id", "class"]].copy()
    work = pd.concat(
        [work.reset_index(drop=True), pd.DataFrame(x, columns=feature_names)],
        axis=1,
    )
    return work.groupby(["split", "participant_id", "class"], as_index=False)[feature_names].mean()


def bootstrap_ratio(same, different, n_boot=2000):
    # Resample pair distances within each comparison type.  This is descriptive
    # uncertainty for the observed participant/class centroid comparisons.
    if not len(same) or not len(different):
        return np.nan, np.nan
    ratios = np.empty(n_boot, dtype=float)
    for i in range(n_boot):
        ratios[i] = RNG.choice(same, len(same), replace=True).mean() / RNG.choice(different, len(different), replace=True).mean()
    return np.quantile(ratios, [0.025, 0.975])


def compare_centroids(centroids, representation):
    feature_columns = [c for c in centroids.columns if c.startswith("f")]
    summary, pairs = [], []
    for split, part in centroids.groupby("split", sort=False):
        same_class, different_class = [], []
        for class_name, group in part.groupby("class", sort=False):
            rows = group[["participant_id"] + feature_columns].to_numpy()
            for left, right in combinations(rows, 2):
                distance = float(np.linalg.norm(left[1:].astype(float) - right[1:].astype(float)))
                same_class.append(distance)
                pairs.append([representation, split, "same_class_different_participants", class_name, str(left[0]), str(right[0]), distance])
        for participant, group in part.groupby("participant_id", sort=False):
            rows = group[["class"] + feature_columns].to_numpy()
            for left, right in combinations(rows, 2):
                distance = float(np.linalg.norm(left[1:].astype(float) - right[1:].astype(float)))
                different_class.append(distance)
                pairs.append([representation, split, "different_classes_same_participant", f"{left[0]}__{right[0]}", str(participant), str(participant), distance])
        same = np.asarray(same_class)
        different = np.asarray(different_class)
        lo, hi = bootstrap_ratio(same, different)
        summary.append({
            "representation": representation, "split": split,
            "participant_class_centroids": len(part),
            "participants": part["participant_id"].nunique(),
            "same_class_different_participants_pairs": len(same),
            "different_classes_same_participant_pairs": len(different),
            "same_class_different_participants_mean": same.mean() if len(same) else np.nan,
            "different_classes_same_participant_mean": different.mean() if len(different) else np.nan,
            "distance_ratio_same_over_different": same.mean() / different.mean() if len(same) and len(different) else np.nan,
            "ratio_bootstrap_95_low": lo, "ratio_bootstrap_95_high": hi,
            "descriptive_interpretation": "supports participant-dominant variation" if len(same) and len(different) and same.mean() > different.mean() else "does not support participant-dominant variation",
        })
    return pd.DataFrame(summary), pd.DataFrame(pairs, columns=["representation", "split", "comparison", "class_or_pair", "participant_a", "participant_b", "distance"])


def class_composition(manifest):
    counts = manifest.pivot_table(index=["split", "participant_id"], columns="acoustic_class", values="cycle_id", aggfunc="size", fill_value=0)
    counts = counts.reindex(columns=CLASSES, fill_value=0)
    counts["total_cycles"] = counts.sum(axis=1)
    counts["classes_present"] = (counts[CLASSES] > 0).sum(axis=1)
    for cls in CLASSES:
        counts[f"proportion_{cls}"] = counts[cls] / counts["total_cycles"]
    return counts.reset_index()


def run_representation(df, raw_x, name):
    x = standardise_from_train(df, raw_x)
    centroids = centroid_table(df, x)
    summary, pairs = compare_centroids(centroids, name)
    centroids.insert(0, "representation", name)
    return summary, pairs, centroids


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    manifest = split_indexed_manifest()
    composition = class_composition(manifest)
    composition.to_csv(OUTPUT / "participant_class_composition.csv", index=False)

    outputs = []
    for loader in (load_embedding_representation, load_mel_representation):
        df, x, name = loader(manifest)
        summary, pairs, centroids = run_representation(df, x, name)
        outputs.extend([(summary, "distance_summary.csv"), (pairs, f"{name}_pair_distances.csv"), (centroids, f"{name}_participant_class_centroids.csv")])
        print("\n", name)
        print(summary.to_string(index=False))

    summaries = pd.concat([item[0] for item in outputs if item[1] == "distance_summary.csv"], ignore_index=True)
    summaries.to_csv(OUTPUT / "distance_summary.csv", index=False)
    for frame, filename in outputs:
        if filename != "distance_summary.csv":
            frame.to_csv(OUTPUT / filename, index=False)
    print(f"\nSaved diagnostic outputs to: {OUTPUT}")


if __name__ == "__main__":
    main()
