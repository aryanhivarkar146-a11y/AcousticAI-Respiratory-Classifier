from pathlib import Path

import numpy as np
import pandas as pd


# ============================================================
# ICBHI CLASS-CONDITIONED DOMAIN-SHIFT ANALYSIS
#
# PURPOSE
#
# Compare acoustic characteristics of the SAME ICBHI class
# between TRAIN and TEST participants.
#
# Main questions:
#
#   1. Does TEST WHEEZE acoustically differ from TRAIN WHEEZE?
#   2. Does TEST CRACKLE differ from TRAIN CRACKLE?
#   3. Does TEST WHEEZE_CRACKLE differ from TRAIN
#      WHEEZE_CRACKLE?
#   4. Is NORMAL also shifted?
#
# This is an analysis-only script.
#
# It does NOT:
#   - train a model
#   - change a checkpoint
#   - tune thresholds
#   - modify the dataset
#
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
    / "icbhi_class_domain_shift"
)

RECORD_STATS_CSV = (
    OUTPUT_DIR
    / "icbhi_class_record_stats.csv"
)

CLASS_SUMMARY_CSV = (
    OUTPUT_DIR
    / "icbhi_class_train_test_summary.csv"
)

PARTICIPANT_CLASS_CSV = (
    OUTPUT_DIR
    / "icbhi_participant_class_stats.csv"
)


# ============================================================
# CONFIGURATION
# ============================================================

EXPECTED_MEL_SHAPE = (
    128,
    188,
)

CLASS_NAMES = [
    "normal",
    "wheeze",
    "crackle",
    "wheeze_crackle",
]


# ============================================================
# MANIFEST
# ============================================================

def load_manifest():

    print()
    print(
        "=" * 70
    )

    print(
        "LOADING ICBHI MANIFEST"
    )

    print(
        "=" * 70
    )

    if not ICBHI_MANIFEST.exists():

        raise FileNotFoundError(
            "ICBHI manifest not found:\n"
            f"{ICBHI_MANIFEST}"
        )

    df = pd.read_csv(
        ICBHI_MANIFEST
    )

    required_columns = {
        "split",
        "patient_id",
        "mel_path",
        "acoustic_class",
    }

    missing = (
        required_columns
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
# MEL PATH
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
            f"Expected Mel shape "
            f"{EXPECTED_MEL_SHAPE}, "
            f"got {mel.shape}:\n"
            f"{path}"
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
#
# These are deliberately computed from the stored Mel
# representation itself.
# ============================================================

def extract_features(
    mel
):

    # --------------------------------------------------------
    # Basic
    # --------------------------------------------------------

    mean_value = float(
        np.mean(mel)
    )

    std_value = float(
        np.std(mel)
    )

    median_value = float(
        np.median(mel)
    )

    abs_mean = float(
        np.mean(
            np.abs(mel)
        )
    )

    rms = float(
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

    mel_indices = np.arange(
        128,
        dtype=np.float32,
    )

    total_energy = (
        np.sum(
            frequency_energy
        )
        +
        1e-8
    )

    centroid = float(
        np.sum(
            mel_indices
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
                    mel_indices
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

    cumulative = np.cumsum(
        frequency_energy
    )

    rolloff_target = (
        0.85
        *
        cumulative[-1]
    )

    rolloff = int(
        np.searchsorted(
            cumulative,
            rolloff_target,
        )
    )

    rolloff = min(
        rolloff,
        127,
    )

    # --------------------------------------------------------
    # Frequency regions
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
        1e-8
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
            1e-8
        )
    )

    # --------------------------------------------------------
    # Temporal statistics
    # --------------------------------------------------------

    frame_energy = np.mean(
        np.abs(mel),
        axis=0,
    )

    temporal_mean = float(
        np.mean(
            frame_energy
        )
    )

    temporal_std = float(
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
            mean_value,

        "mel_std":
            std_value,

        "mel_median":
            median_value,

        "mel_abs_mean":
            abs_mean,

        "mel_rms":
            rms,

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
            temporal_mean,

        "temporal_energy_std":
            temporal_std,

        "temporal_difference":
            temporal_difference,
    }


# ============================================================
# RECORD-LEVEL EXTRACTION
# ============================================================

def extract_record_statistics(
    df
):

    print()
    print(
        "=" * 70
    )

    print(
        "EXTRACTING CLASS-CONDITIONED FEATURES"
    )

    print(
        "=" * 70
    )

    rows = []

    total = len(df)

    for counter, (_, row) in enumerate(
        df.iterrows(),
        start=1,
    ):

        mel = load_mel(
            row["mel_path"]
        )

        features = (
            extract_features(
                mel
            )
        )

        output = {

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

        output.update(
            features
        )

        rows.append(
            output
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
# CLASS-LEVEL TRAIN VS TEST SUMMARY
# ============================================================

def build_class_summary(
    record_df
):

    feature_columns = [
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

    rows = []

    for class_name in CLASS_NAMES:

        for split_name in [
            "train",
            "validation",
            "test",
        ]:

            subset = record_df[
                (
                    record_df[
                        "acoustic_class"
                    ]
                    ==
                    class_name
                )
                &
                (
                    record_df[
                        "split"
                    ]
                    ==
                    split_name
                )
            ]

            if subset.empty:

                continue

            row = {

                "class":
                    class_name,

                "split":
                    split_name,

                "recordings":
                    int(
                        len(subset)
                    ),

                "participants":
                    int(
                        subset[
                            "patient_id"
                        ]
                        .nunique()
                    ),
            }

            for feature in feature_columns:

                values = (
                    subset[
                        feature
                    ]
                    .to_numpy(
                        dtype=np.float64
                    )
                )

                row[
                    f"{feature}_mean"
                ] = float(
                    np.mean(
                        values
                    )
                )

                row[
                    f"{feature}_std"
                ] = float(
                    np.std(
                        values
                    )
                )

                row[
                    f"{feature}_median"
                ] = float(
                    np.median(
                        values
                    )
                )

            rows.append(
                row
            )

    return pd.DataFrame(
        rows
    )


# ============================================================
# TRAIN VS TEST EFFECT SIZE
#
# Simple standardized difference:
#
#   (test_mean - train_mean)
#   ------------------------
#      pooled standard deviation
#
# Large absolute values indicate stronger shift.
# ============================================================

def calculate_effect_sizes(
    record_df
):

    feature_columns = [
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

    rows = []

    for class_name in CLASS_NAMES:

        train = record_df[
            (
                record_df[
                    "acoustic_class"
                ]
                ==
                class_name
            )
            &
            (
                record_df[
                    "split"
                ]
                ==
                "train"
            )
        ]

        test = record_df[
            (
                record_df[
                    "acoustic_class"
                ]
                ==
                class_name
            )
            &
            (
                record_df[
                    "split"
                ]
                ==
                "test"
            )
        ]

        if train.empty or test.empty:

            continue

        for feature in feature_columns:

            train_values = (
                train[
                    feature
                ]
                .to_numpy(
                    dtype=np.float64
                )
            )

            test_values = (
                test[
                    feature
                ]
                .to_numpy(
                    dtype=np.float64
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
                        len(
                            train_values
                        )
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
                        len(
                            test_values
                        )
                        -
                        1
                    )
                    *
                    test_std
                    ** 2
                )
            ) / max(
                (
                    len(
                        train_values
                    )
                    +
                    len(
                        test_values
                    )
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

            effect_size = (
                test_mean
                -
                train_mean
            ) / pooled_std

            rows.append(
                {

                    "class":
                        class_name,

                    "feature":
                        feature,

                    "train_mean":
                        train_mean,

                    "test_mean":
                        test_mean,

                    "train_std":
                        train_std,

                    "test_std":
                        test_std,

                    "mean_difference":
                        test_mean
                        -
                        train_mean,

                    "standardized_difference":
                        effect_size,

                    "absolute_effect_size":
                        abs(
                            effect_size
                        ),
                }
            )

    return pd.DataFrame(
        rows
    )


# ============================================================
# PRINT MAIN RESULTS
# ============================================================

def print_class_summary(
    summary
):

    print()
    print(
        "=" * 70
    )

    print(
        "CLASS-CONDITIONED TRAIN / TEST SUMMARY"
    )

    print(
        "=" * 70
    )

    key_features = [
        "mel_centroid_mean",
        "mel_bandwidth_mean",
        "mel_rolloff_85_mean",
        "low_band_ratio_mean",
        "mid_band_ratio_mean",
        "high_band_ratio_mean",
        "spectral_flatness_mean",
        "temporal_energy_std_mean",
        "temporal_difference_mean",
    ]

    available = [
        x
        for x in key_features
        if x in summary.columns
    ]

    print()

    print(
        summary[
            [
                "class",
                "split",
                "recordings",
                "participants",
            ]
            +
            available
        ].to_string(
            index=False,
            float_format=lambda x:
            f"{x:.6f}",
        )
    )


# ============================================================
# PRINT LARGEST SHIFTS
# ============================================================

def print_effect_sizes(
    effects
):

    print()
    print(
        "=" * 70
    )

    print(
        "LARGEST TRAIN -> TEST CLASS-CONDITIONED SHIFTS"
    )

    print(
        "=" * 70
    )

    # --------------------------------------------------------
    # Top 5 shifts per class
    # --------------------------------------------------------

    for class_name in CLASS_NAMES:

        subset = effects[
            effects["class"]
            ==
            class_name
        ].sort_values(
            "absolute_effect_size",
            ascending=False,
        )

        print()
        print(
            f"{class_name.upper()}"
        )

        print(
            subset[
                [
                    "feature",
                    "train_mean",
                    "test_mean",
                    "mean_difference",
                    "standardized_difference",
                    "absolute_effect_size",
                ]
            ]
            .head(5)
            .to_string(
                index=False,
                float_format=lambda x:
                f"{x:.6f}",
            )
        )

    # --------------------------------------------------------
    # Global top shifts
    # --------------------------------------------------------

    print()
    print(
        "GLOBAL TOP 15 EFFECT SIZES"
    )

    top = (
        effects
        .sort_values(
            "absolute_effect_size",
            ascending=False,
        )
        .head(15)
    )

    print(
        top[
            [
                "class",
                "feature",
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
# PARTICIPANT-CLASS SUMMARY
# ============================================================

def build_participant_class_summary(
    record_df
):

    feature_columns = [
        "mel_centroid",
        "mel_bandwidth",
        "mel_rolloff_85",
        "low_band_ratio",
        "mid_band_ratio",
        "high_band_ratio",
        "spectral_flatness",
        "temporal_energy_std",
        "temporal_difference",
    ]

    rows = []

    grouped = record_df.groupby(
        [
            "split",
            "patient_id",
            "acoustic_class",
        ]
    )

    for (
        split,
        participant,
        class_name,
    ), subset in grouped:

        row = {

            "split":
                split,

            "patient_id":
                participant,

            "acoustic_class":
                class_name,

            "recordings":
                int(
                    len(subset)
                ),
        }

        for feature in feature_columns:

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

    return pd.DataFrame(
        rows
    )


# ============================================================
# MAIN
# ============================================================

def main():

    print()
    print(
        "=" * 70
    )

    print(
        "ICBHI CLASS-CONDITIONED DOMAIN-SHIFT ANALYSIS"
    )

    print(
        "=" * 70
    )

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    # --------------------------------------------------------
    # Manifest
    # --------------------------------------------------------

    df = load_manifest()

    print()
    print(
        f"Total recordings: "
        f"{len(df):,}"
    )

    print()
    print(
        "Class distribution:"
    )

    print(
        df[
            "acoustic_class"
        ]
        .value_counts()
        .to_string()
    )

    # --------------------------------------------------------
    # Record features
    # --------------------------------------------------------

    record_df = (
        extract_record_statistics(
            df
        )
    )

    # --------------------------------------------------------
    # Summary
    # --------------------------------------------------------

    summary = (
        build_class_summary(
            record_df
        )
    )

    # --------------------------------------------------------
    # Effect sizes
    # --------------------------------------------------------

    effects = (
        calculate_effect_sizes(
            record_df
        )
    )

    # --------------------------------------------------------
    # Participant × class
    # --------------------------------------------------------

    participant_class = (
        build_participant_class_summary(
            record_df
        )
    )

    # --------------------------------------------------------
    # Print
    # --------------------------------------------------------

    print_class_summary(
        summary
    )

    print_effect_sizes(
        effects
    )

    # --------------------------------------------------------
    # Save
    #
    # Add effect-size information to a separate summary file.
    # --------------------------------------------------------

    record_df.to_csv(
        RECORD_STATS_CSV,
        index=False,
    )

    summary.to_csv(
        CLASS_SUMMARY_CSV,
        index=False,
    )

    participant_class.to_csv(
        PARTICIPANT_CLASS_CSV,
        index=False,
    )

    # --------------------------------------------------------
    # Save effect sizes alongside the class summary filename
    # using a clearly named extra CSV.
    # --------------------------------------------------------

    effect_csv = (
        OUTPUT_DIR
        / "icbhi_train_test_class_effect_sizes.csv"
    )

    effects.to_csv(
        effect_csv,
        index=False,
    )

    # --------------------------------------------------------
    # Final
    # --------------------------------------------------------

    print()
    print(
        "=" * 70
    )

    print(
        "CLASS-CONDITIONED DOMAIN ANALYSIS COMPLETE"
    )

    print(
        "=" * 70
    )

    print()
    print(
        "Record statistics:"
    )

    print(
        RECORD_STATS_CSV
    )

    print()
    print(
        "Train/test class summary:"
    )

    print(
        CLASS_SUMMARY_CSV
    )

    print()
    print(
        "Participant × class statistics:"
    )

    print(
        PARTICIPANT_CLASS_CSV
    )

    print()
    print(
        "Effect sizes:"
    )

    print(
        effect_csv
    )


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":

    main()