from pathlib import Path

import numpy as np
import pandas as pd


# ============================================================
# ICBHI CLASS-CONDITIONED PARTICIPANT-LEVEL SHIFT ANALYSIS
#
# PURPOSE
#
# Previous analysis found train -> test shifts when treating
# individual recordings as independent observations.
#
# This script asks the stronger question:
#
#   Within each acoustic class,
#   do TEST PARTICIPANTS differ acoustically from
#   TRAIN PARTICIPANTS?
#
# This is a participant-level analysis.
#
# IMPORTANT:
#
#   Each participant contributes at most ONE value per
#   feature/class combination.
#
# This reduces the risk that a participant with many recordings
# dominates the comparison.
#
# NO TRAINING
# NO MODEL MODIFICATION
# NO THRESHOLD TUNING
# ============================================================


# ============================================================
# PATHS
# ============================================================

PROJECT_ROOT = Path(
    r"C:\Offline Edge-AI Acoustic model"
)

ICBHI_MANIFEST = (
    PROJECT_ROOT
    / "results"
    / "option_b"
    / "manifests"
    / "icbhi_mel_manifest.csv"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "results"
    / "option_b"
    / "evaluation"
    / "icbhi_participant_class_shift"
)

RECORD_FEATURES_CSV = (
    OUTPUT_DIR
    / "record_features.csv"
)

PARTICIPANT_CLASS_CSV = (
    OUTPUT_DIR
    / "participant_class_features.csv"
)

SHIFT_CSV = (
    OUTPUT_DIR
    / "participant_level_class_shift.csv"
)


# ============================================================
# EXPECTED MEL
# ============================================================

EXPECTED_MEL_SHAPE = (
    128,
    188,
)


# ============================================================
# CLASSES
# ============================================================

CLASS_NAMES = [
    "normal",
    "wheeze",
    "crackle",
    "wheeze_crackle",
]


# ============================================================
# FEATURES
# ============================================================

FEATURE_COLUMNS = [
    "mel_mean",
    "mel_std",
    "mel_median",
    "mel_abs_mean",
    "mel_rms",
    "mel_centroid",
    "mel_bandwidth",
    "mel_rolloff_85",
    "low_band_ratio",
    "mid_band_ratio",
    "high_band_ratio",
    "spectral_flatness",
    "temporal_energy_mean",
    "temporal_energy_std",
    "temporal_difference",
]


# ============================================================
# MANIFEST
# ============================================================

def load_manifest():

    print()
    print("=" * 70)
    print("LOADING ICBHI MANIFEST")
    print("=" * 70)

    if not ICBHI_MANIFEST.exists():

        raise FileNotFoundError(
            "ICBHI manifest not found:\n"
            f"{ICBHI_MANIFEST}"
        )

    df = pd.read_csv(
        ICBHI_MANIFEST
    )

    required = {
        "split",
        "patient_id",
        "mel_path",
        "acoustic_class",
    }

    missing = (
        required
        -
        set(df.columns)
    )

    if missing:

        raise ValueError(
            "Missing required columns: "
            f"{sorted(missing)}"
        )

    df["split"] = (
        df["split"]
        .astype(str)
    )

    df["patient_id"] = (
        df["patient_id"]
        .astype(str)
    )

    df["acoustic_class"] = (
        df["acoustic_class"]
        .astype(str)
    )

    return df


# ============================================================
# RESOLVE PATH
# ============================================================

def resolve_mel_path(
    mel_path
):

    path = Path(
        str(mel_path)
    )

    if path.is_absolute():

        return path

    return (
        PROJECT_ROOT
        / path
    )


# ============================================================
# LOAD MEL
# ============================================================

def load_mel(
    mel_path
):

    path = resolve_mel_path(
        mel_path
    )

    if not path.exists():

        raise FileNotFoundError(
            f"Mel file not found:\n{path}"
        )

    mel = np.load(
        path
    )

    mel = np.asarray(
        mel,
        dtype=np.float32,
    )

    if mel.shape != EXPECTED_MEL_SHAPE:

        raise ValueError(
            f"Unexpected Mel shape "
            f"{mel.shape}:\n{path}"
        )

    if not np.isfinite(
        mel
    ).all():

        raise ValueError(
            f"NaN/Inf found:\n{path}"
        )

    return mel


# ============================================================
# FEATURE EXTRACTION
# ============================================================

def extract_features(
    mel
):

    # --------------------------------------------------------
    # Basic statistics
    # --------------------------------------------------------

    mel_mean = float(
        np.mean(mel)
    )

    mel_std = float(
        np.std(mel)
    )

    mel_median = float(
        np.median(mel)
    )

    mel_abs_mean = float(
        np.mean(
            np.abs(mel)
        )
    )

    mel_rms = float(
        np.sqrt(
            np.mean(
                mel ** 2
            )
        )
    )

    # --------------------------------------------------------
    # Frequency profile
    # --------------------------------------------------------

    frequency_energy = np.mean(
        np.abs(mel),
        axis=1,
    )

    mel_bins = np.arange(
        128,
        dtype=np.float64,
    )

    total_energy = (
        np.sum(
            frequency_energy
        )
        +
        1e-12
    )

    centroid = float(
        np.sum(
            mel_bins
            *
            frequency_energy
        )
        /
        total_energy
    )

    bandwidth = float(
        np.sqrt(
            np.sum(
                (
                    mel_bins
                    -
                    centroid
                ) ** 2
                *
                frequency_energy
            )
            /
            total_energy
        )
    )

    cumulative_energy = (
        np.cumsum(
            frequency_energy
        )
    )

    rolloff_target = (
        0.85
        *
        cumulative_energy[-1]
    )

    rolloff = int(
        np.searchsorted(
            cumulative_energy,
            rolloff_target,
        )
    )

    rolloff = min(
        rolloff,
        127,
    )

    # --------------------------------------------------------
    # Broad Mel regions
    # --------------------------------------------------------

    low_end = 128 // 3

    mid_end = (
        2 * 128
    ) // 3

    low_energy = float(
        np.mean(
            frequency_energy[
                :low_end
            ]
        )
    )

    mid_energy = float(
        np.mean(
            frequency_energy[
                low_end:mid_end
            ]
        )
    )

    high_energy = float(
        np.mean(
            frequency_energy[
                mid_end:
            ]
        )
    )

    band_total = (
        low_energy
        +
        mid_energy
        +
        high_energy
        +
        1e-12
    )

    low_ratio = (
        low_energy
        /
        band_total
    )

    mid_ratio = (
        mid_energy
        /
        band_total
    )

    high_ratio = (
        high_energy
        /
        band_total
    )

    # --------------------------------------------------------
    # Spectral flatness
    # --------------------------------------------------------

    safe_energy = (
        frequency_energy
        +
        1e-8
    )

    geometric_mean = float(
        np.exp(
            np.mean(
                np.log(
                    safe_energy
                )
            )
        )
    )

    arithmetic_mean = float(
        np.mean(
            safe_energy
        )
    )

    spectral_flatness = (
        geometric_mean
        /
        (
            arithmetic_mean
            +
            1e-12
        )
    )

    # --------------------------------------------------------
    # Temporal statistics
    # --------------------------------------------------------

    frame_energy = np.mean(
        np.abs(mel),
        axis=0,
    )

    temporal_energy_mean = float(
        np.mean(
            frame_energy
        )
    )

    temporal_energy_std = float(
        np.std(
            frame_energy
        )
    )

    if mel.shape[1] > 1:

        temporal_difference = float(
            np.mean(
                np.abs(
                    np.diff(
                        mel,
                        axis=1,
                    )
                )
            )
        )

    else:

        temporal_difference = 0.0

    return {

        "mel_mean":
            mel_mean,

        "mel_std":
            mel_std,

        "mel_median":
            mel_median,

        "mel_abs_mean":
            mel_abs_mean,

        "mel_rms":
            mel_rms,

        "mel_centroid":
            centroid,

        "mel_bandwidth":
            bandwidth,

        "mel_rolloff_85":
            float(
                rolloff
            ),

        "low_band_ratio":
            low_ratio,

        "mid_band_ratio":
            mid_ratio,

        "high_band_ratio":
            high_ratio,

        "spectral_flatness":
            spectral_flatness,

        "temporal_energy_mean":
            temporal_energy_mean,

        "temporal_energy_std":
            temporal_energy_std,

        "temporal_difference":
            temporal_difference,
    }


# ============================================================
# RECORD FEATURE EXTRACTION
# ============================================================

def build_record_features(
    df
):

    print()
    print("=" * 70)
    print(
        "EXTRACTING RECORD-LEVEL FEATURES"
    )
    print("=" * 70)

    rows = []

    total = len(df)

    for counter, (_, row) in enumerate(
        df.iterrows(),
        start=1,
    ):

        mel = load_mel(
            row["mel_path"]
        )

        features = extract_features(
            mel
        )

        record = {

            "patient_id":
                str(
                    row["patient_id"]
                ),

            "split":
                str(
                    row["split"]
                ),

            "acoustic_class":
                str(
                    row["acoustic_class"]
                ),

            "mel_path":
                str(
                    row["mel_path"]
                ),
        }

        record.update(
            features
        )

        rows.append(
            record
        )

        if (
            counter % 500 == 0
            or
            counter == total
        ):

            print(
                f"[{counter:,}/{total:,}] "
                "processed"
            )

    return pd.DataFrame(
        rows
    )


# ============================================================
# PARTICIPANT × CLASS AGGREGATION
#
# For each:
#
#   split
#   participant
#   class
#
# calculate the mean acoustic feature.
#
# Therefore each participant contributes ONE value to a
# participant-level comparison.
# ============================================================

def build_participant_class_features(
    record_df
):

    print()
    print("=" * 70)
    print(
        "BUILDING PARTICIPANT × CLASS FEATURES"
    )
    print("=" * 70)

    grouped = (
        record_df
        .groupby(
            [
                "split",
                "patient_id",
                "acoustic_class",
            ]
        )
    )

    rows = []

    for (
        split,
        patient_id,
        acoustic_class,
    ), subset in grouped:

        row = {

            "split":
                split,

            "patient_id":
                patient_id,

            "acoustic_class":
                acoustic_class,

            "recordings":
                int(
                    len(subset)
                ),
        }

        for feature in FEATURE_COLUMNS:

            row[
                f"{feature}_mean"
            ] = float(
                subset[
                    feature
                ].mean()
            )

            row[
                f"{feature}_std"
            ] = float(
                subset[
                    feature
                ].std()
            )

        rows.append(
            row
        )

    result = pd.DataFrame(
        rows
    )

    return result


# ============================================================
# EFFECT SIZE
#
# Here train/test observations are participants, not recordings.
#
# Cohen-style standardized mean difference:
#
#   test_mean - train_mean
#   ----------------------
#        pooled_std
#
# ============================================================

def standardized_difference(
    train_values,
    test_values,
):

    train_values = np.asarray(
        train_values,
        dtype=np.float64,
    )

    test_values = np.asarray(
        test_values,
        dtype=np.float64,
    )

    train_values = (
        train_values[
            np.isfinite(
                train_values
            )
        ]
    )

    test_values = (
        test_values[
            np.isfinite(
                test_values
            )
        ]
    )

    if len(train_values) < 2:

        return np.nan

    if len(test_values) < 2:

        return np.nan

    train_mean = float(
        np.mean(
            train_values
        )
    )

    test_mean = float(
        np.mean(
            test_values
        )
    )

    train_std = float(
        np.std(
            train_values,
            ddof=1,
        )
    )

    test_std = float(
        np.std(
            test_values,
            ddof=1,
        )
    )

    pooled_variance = (
        (
            (
                len(train_values)
                -
                1
            )
            *
            train_std
            ** 2
        )
        +
        (
            (
                len(test_values)
                -
                1
            )
            *
            test_std
            ** 2
        )
    )
    
    max(
        (
            len(train_values)
            +
            len(test_values)
            -
            2
        ),
        1,
    )

    pooled_std = float(
        np.sqrt(
            pooled_variance
            +
            1e-12
        )
    )

    if pooled_std < 1e-10:

        return 0.0

    return float(
        (
            test_mean
            -
            train_mean
        )
        /
        pooled_std
    )


# ============================================================
# TRAIN -> TEST PARTICIPANT-LEVEL SHIFT
# ============================================================

def build_shift_table(
    participant_df
):

    print()
    print("=" * 70)
    print(
        "CALCULATING PARTICIPANT-LEVEL TRAIN -> TEST SHIFTS"
    )
    print("=" * 70)

    rows = []

    for class_name in CLASS_NAMES:

        class_data = (
            participant_df[
                participant_df[
                    "acoustic_class"
                ]
                ==
                class_name
            ]
        )

        train_participants = (
            class_data[
                class_data[
                    "split"
                ]
                ==
                "train"
            ]
        )

        test_participants = (
            class_data[
                class_data[
                    "split"
                ]
                ==
                "test"
            ]
        )

        if (
            train_participants.empty
            or
            test_participants.empty
        ):

            continue

        train_count = (
            train_participants[
                "patient_id"
            ]
            .nunique()
        )

        test_count = (
            test_participants[
                "patient_id"
            ]
            .nunique()
        )

        for feature in FEATURE_COLUMNS:

            column = (
                f"{feature}_mean"
            )

            train_values = (
                train_participants[
                    column
                ]
                .to_numpy(
                    dtype=np.float64
                )
            )

            test_values = (
                test_participants[
                    column
                ]
                .to_numpy(
                    dtype=np.float64
                )
            )

            effect = (
                standardized_difference(
                    train_values,
                    test_values,
                )
            )

            train_mean = float(
                np.mean(
                    train_values
                )
            )

            test_mean = float(
                np.mean(
                    test_values
                )
            )

            rows.append(
                {

                    "class":
                        class_name,

                    "feature":
                        feature,

                    "train_participants":
                        train_count,

                    "test_participants":
                        test_count,

                    "train_mean":
                        train_mean,

                    "test_mean":
                        test_mean,

                    "mean_difference":
                        test_mean
                        -
                        train_mean,

                    "standardized_difference":
                        effect,

                    "absolute_effect_size":
                        (
                            abs(effect)
                            if np.isfinite(
                                effect
                            )
                            else np.nan
                        ),
                }
            )

    return pd.DataFrame(
        rows
    )


# ============================================================
# PRINT RESULTS
# ============================================================

def print_class_results(
    shift_df
):

    print()
    print("=" * 70)
    print(
        "PARTICIPANT-LEVEL CLASS-CONDITIONED SHIFTS"
    )
    print("=" * 70)

    for class_name in CLASS_NAMES:

        subset = (
            shift_df[
                shift_df["class"]
                ==
                class_name
            ]
            .sort_values(
                "absolute_effect_size",
                ascending=False,
            )
        )

        print()
        print(
            class_name.upper()
        )

        if subset.empty:

            print(
                "  No results."
            )

            continue

        print(
            subset[
                [
                    "feature",
                    "train_participants",
                    "test_participants",
                    "train_mean",
                    "test_mean",
                    "mean_difference",
                    "standardized_difference",
                    "absolute_effect_size",
                ]
            ]
            .head(8)
            .to_string(
                index=False,
                float_format=lambda x:
                f"{x:.6f}",
            )
        )


# ============================================================
# TOP GLOBAL SHIFTS
# ============================================================

def print_global_results(
    shift_df
):

    print()
    print("=" * 70)
    print(
        "GLOBAL TOP PARTICIPANT-LEVEL SHIFTS"
    )
    print("=" * 70)

    top = (
        shift_df
        .sort_values(
            "absolute_effect_size",
            ascending=False,
        )
        .head(20)
    )

    print()

    print(
        top[
            [
                "class",
                "feature",
                "train_participants",
                "test_participants",
                "standardized_difference",
                "absolute_effect_size",
            ]
        ].to_string(
            index=False,
            float_format=lambda x:
            f"{x:.6f}",
        )
    )


# ============================================================
# SHIFT BY CLASS
# ============================================================

def print_class_shift_overview(
    shift_df
):

    print()
    print("=" * 70)
    print(
        "MAXIMUM PARTICIPANT-LEVEL SHIFT BY CLASS"
    )
    print("=" * 70)

    rows = []

    for class_name in CLASS_NAMES:

        subset = (
            shift_df[
                shift_df["class"]
                ==
                class_name
            ]
        )

        if subset.empty:

            continue

        largest = (
            subset
            .sort_values(
                "absolute_effect_size",
                ascending=False,
            )
            .iloc[0]
        )

        rows.append(
            {

                "class":
                    class_name,

                "largest_feature":
                    largest["feature"],

                "effect_size":
                    largest[
                        "standardized_difference"
                    ],

                "absolute_effect_size":
                    largest[
                        "absolute_effect_size"
                    ],

                "train_participants":
                    largest[
                        "train_participants"
                    ],

                "test_participants":
                    largest[
                        "test_participants"
                    ],
            }
        )

    overview = pd.DataFrame(
        rows
    )

    print()

    print(
        overview.to_string(
            index=False,
            float_format=lambda x:
            f"{x:.6f}",
        )
    )


# ============================================================
# PARTICIPANT COUNTS
# ============================================================

def print_participant_counts(
    participant_df
):

    print()
    print("=" * 70)
    print(
        "PARTICIPANT COUNTS PER CLASS"
    )
    print("=" * 70)

    table = (
        participant_df
        .groupby(
            [
                "split",
                "acoustic_class",
            ]
        )[
            "patient_id"
        ]
        .nunique()
        .unstack(
            fill_value=0
        )
    )

    for class_name in CLASS_NAMES:

        if class_name not in table.columns:

            table[
                class_name
            ] = 0

    table = (
        table[
            CLASS_NAMES
        ]
        .reset_index()
    )

    print()

    print(
        table.to_string(
            index=False
        )
    )


# ============================================================
# MAIN
# ============================================================

def main():

    print()
    print("=" * 70)
    print(
        "ICBHI CLASS-CONDITIONED PARTICIPANT SHIFT ANALYSIS"
    )
    print("=" * 70)

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    # --------------------------------------------------------
    # Load manifest
    # --------------------------------------------------------

    df = load_manifest()

    print()
    print(
        f"Total recordings: "
        f"{len(df):,}"
    )

    # --------------------------------------------------------
    # Record-level features
    # --------------------------------------------------------

    record_df = (
        build_record_features(
            df
        )
    )

    # Save intermediate record-level features
    record_df.to_csv(
        RECORD_FEATURES_CSV,
        index=False,
    )

    # --------------------------------------------------------
    # Participant × class features
    # --------------------------------------------------------

    participant_df = (
        build_participant_class_features(
            record_df
        )
    )

    participant_df.to_csv(
        PARTICIPANT_CLASS_CSV,
        index=False,
    )

    # --------------------------------------------------------
    # Participant counts
    # --------------------------------------------------------

    print_participant_counts(
        participant_df
    )

    # --------------------------------------------------------
    # Train -> test shift
    # --------------------------------------------------------

    shift_df = (
        build_shift_table(
            participant_df
        )
    )

    # --------------------------------------------------------
    # Print
    # --------------------------------------------------------

    print_class_results(
        shift_df
    )

    print_global_results(
        shift_df
    )

    print_class_shift_overview(
        shift_df
    )

    # --------------------------------------------------------
    # Save
    # --------------------------------------------------------

    shift_df.to_csv(
        SHIFT_CSV,
        index=False,
    )

    # --------------------------------------------------------
    # Final
    # --------------------------------------------------------

    print()
    print("=" * 70)
    print(
        "PARTICIPANT-LEVEL CLASS SHIFT ANALYSIS COMPLETE"
    )
    print("=" * 70)

    print()
    print(
        "Record features:"
    )

    print(
        RECORD_FEATURES_CSV
    )

    print()
    print(
        "Participant × class features:"
    )

    print(
        PARTICIPANT_CLASS_CSV
    )

    print()
    print(
        "Train -> test shift results:"
    )

    print(
        SHIFT_CSV
    )


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":

    main()