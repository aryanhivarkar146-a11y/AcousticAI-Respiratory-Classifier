from pathlib import Path

import numpy as np
import pandas as pd


# ============================================================
# ICBHI PARTICIPANT DOMAIN-SHIFT ANALYSIS
#
# PURPOSE
#
# Compare acoustic characteristics across:
#
#   1. ICBHI TRAIN participants
#   2. ICBHI VALIDATION participants
#   3. ICBHI TEST participants
#
# Also compare:
#
#   HARD test participants
#   vs
#   BETTER-performing test participants
#
# This is an ANALYSIS-ONLY script.
#
# It does NOT:
#   - train
#   - modify models
#   - modify checkpoints
#   - tune thresholds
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
    / "icbhi_domain_shift"
)


PARTICIPANT_STATS_CSV = (
    OUTPUT_DIR
    / "icbhi_participant_acoustic_stats.csv"
)

SPLIT_SUMMARY_CSV = (
    OUTPUT_DIR
    / "icbhi_split_acoustic_summary.csv"
)

HARD_VS_BETTER_CSV = (
    OUTPUT_DIR
    / "icbhi_hard_vs_better_summary.csv"
)

RECORD_STATS_CSV = (
    OUTPUT_DIR
    / "icbhi_record_acoustic_stats.csv"
)


# ============================================================
# TEST PARTICIPANTS FROM THE V5 ANALYSIS
#
# Hardest:
#   199, 223, 149, 226, 113
#
# Better-performing:
#   177, 110, 195, 210, 112
#
# These IDs come from the completed V5 participant analysis.
# ============================================================

HARD_TEST_PARTICIPANTS = {
    "199",
    "223",
    "149",
    "226",
    "113",
}

BETTER_TEST_PARTICIPANTS = {
    "177",
    "110",
    "195",
    "210",
    "112",
}


# ============================================================
# EXPECTED MEL SHAPE
# ============================================================

EXPECTED_MEL_SHAPE = (
    128,
    188,
)


# ============================================================
# DATASET LOADING
# ============================================================

def load_manifest():

    print()
    print(
        "=" * 70
    )

    print(
        "LOADING ICBHI MEL MANIFEST"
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
            "Manifest is missing required "
            f"columns: {sorted(missing)}"
        )

    df["patient_id"] = (
        df["patient_id"]
        .astype(str)
    )

    df["split"] = (
        df["split"]
        .astype(str)
    )

    df["acoustic_class"] = (
        df["acoustic_class"]
        .astype(str)
    )

    print()

    print(
        f"Manifest rows: "
        f"{len(df):,}"
    )

    print()

    print(
        "Split distribution:"
    )

    print(
        df["split"]
        .value_counts()
        .sort_index()
        .to_string()
    )

    return df


# ============================================================
# RESOLVE MEL PATH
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
            f"NaN/Inf detected:\n{path}"
        )

    return mel


# ============================================================
# ACOUSTIC FEATURES FROM MEL
#
# These statistics intentionally avoid assuming the exact
# original FFT/sample-rate configuration.
#
# They describe the stored Mel representation itself.
# ============================================================

def calculate_mel_features(
    mel
):

    # --------------------------------------------------------
    # Basic statistics
    # --------------------------------------------------------

    mean_value = float(
        np.mean(mel)
    )

    std_value = float(
        np.std(mel)
    )

    min_value = float(
        np.min(mel)
    )

    max_value = float(
        np.max(mel)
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
                np.square(mel)
            )
        )
    )

    # --------------------------------------------------------
    # Row-wise mean energy
    #
    # Shape:
    #   128
    #
    # One value for each Mel frequency bin.
    # --------------------------------------------------------

    row_energy = np.mean(
        np.abs(mel),
        axis=1,
    )

    # --------------------------------------------------------
    # Time-wise mean energy
    #
    # Shape:
    #   188
    # --------------------------------------------------------

    time_energy = np.mean(
        np.abs(mel),
        axis=0,
    )

    # --------------------------------------------------------
    # Frequency-band energy ratios
    #
    # Divide the 128 Mel bins into three broad regions.
    # These are normalized Mel-bin regions, not Hz regions.
    # --------------------------------------------------------

    low_end = 128 // 3

    mid_end = (
        2 * 128
    ) // 3

    low_energy = float(
        np.mean(
            row_energy[
                :low_end
            ]
        )
    )

    mid_energy = float(
        np.mean(
            row_energy[
                low_end:mid_end
            ]
        )
    )

    high_energy = float(
        np.mean(
            row_energy[
                mid_end:
            ]
        )
    )

    total_band_energy = (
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
        total_band_energy
    )

    mid_ratio = (
        mid_energy
        /
        total_band_energy
    )

    high_ratio = (
        high_energy
        /
        total_band_energy
    )

    # --------------------------------------------------------
    # Mel-bin spectral centroid
    #
    # Uses Mel-bin indices 0...127.
    # It is a representation-space centroid.
    # --------------------------------------------------------

    mel_bins = np.arange(
        len(row_energy),
        dtype=np.float32,
    )

    energy_sum = (
        np.sum(
            row_energy
        )
        +
        1e-8
    )

    centroid = float(
        np.sum(
            mel_bins
            *
            row_energy
        )
        /
        energy_sum
    )

    # --------------------------------------------------------
    # Spectral bandwidth in Mel-bin units
    # --------------------------------------------------------

    bandwidth = float(
        np.sqrt(
            np.sum(
                (
                    (
                        mel_bins
                        -
                        centroid
                    )
                    ** 2
                )
                *
                row_energy
            )
            /
            energy_sum
        )
    )

    # --------------------------------------------------------
    # Rolloff
    #
    # 85% cumulative energy location.
    # --------------------------------------------------------

    cumulative = np.cumsum(
        row_energy
    )

    rolloff_target = (
        0.85
        *
        cumulative[-1]
    )

    rolloff_index = int(
        np.searchsorted(
            cumulative,
            rolloff_target,
        )
    )

    rolloff_index = min(
        rolloff_index,
        127,
    )

    # --------------------------------------------------------
    # Spectral flatness
    #
    # Geometric mean / arithmetic mean.
    # --------------------------------------------------------

    safe_energy = (
        row_energy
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
    # Temporal variation
    # --------------------------------------------------------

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

    # --------------------------------------------------------
    # Temporal energy variation
    # --------------------------------------------------------

    time_mean = float(
        np.mean(
            time_energy
        )
    )

    time_std = float(
        np.std(
            time_energy
        )
    )

    # --------------------------------------------------------
    # Active frame ratio
    #
    # Frames whose mean energy is above the median frame energy.
    # --------------------------------------------------------

    frame_median = np.median(
        time_energy
    )

    active_frame_ratio = float(
        np.mean(
            time_energy
            >
            frame_median
        )
    )

    return {

        "mel_mean":
            mean_value,

        "mel_std":
            std_value,

        "mel_min":
            min_value,

        "mel_max":
            max_value,

        "mel_median":
            median_value,

        "mel_abs_mean":
            abs_mean,

        "mel_rms":
            rms,

        "low_band_energy":
            low_energy,

        "mid_band_energy":
            mid_energy,

        "high_band_energy":
            high_energy,

        "low_band_ratio":
            low_ratio,

        "mid_band_ratio":
            mid_ratio,

        "high_band_ratio":
            high_ratio,

        "mel_centroid":
            centroid,

        "mel_bandwidth":
            bandwidth,

        "mel_rolloff_85":
            float(
                rolloff_index
            ),

        "mel_spectral_flatness":
            spectral_flatness,

        "temporal_difference":
            temporal_difference,

        "temporal_energy_mean":
            time_mean,

        "temporal_energy_std":
            time_std,

        "active_frame_ratio":
            active_frame_ratio,
    }


# ============================================================
# RECORD-LEVEL ANALYSIS
# ============================================================

def analyze_records(
    df
):

    print()
    print(
        "=" * 70
    )

    print(
        "EXTRACTING RECORD-LEVEL ACOUSTIC FEATURES"
    )

    print(
        "=" * 70
    )

    records = []

    total = len(df)

    for counter, (_, row) in enumerate(
        df.iterrows(),
        start=1,
    ):

        mel = load_mel(
            row["mel_path"]
        )

        features = (
            calculate_mel_features(
                mel
            )
        )

        record = {

            "dataset_index":
                int(counter - 1),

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

        records.append(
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

    result = pd.DataFrame(
        records
    )

    return result


# ============================================================
# PARTICIPANT-LEVEL AGGREGATION
# ============================================================

def aggregate_participants(
    record_df
):

    feature_columns = [
        column
        for column in record_df.columns
        if column not in {
            "dataset_index",
            "patient_id",
            "split",
            "acoustic_class",
            "mel_path",
        }
    ]

    grouped = (
        record_df
        .groupby(
            [
                "split",
                "patient_id",
            ]
        )
        [
            feature_columns
        ]
        .agg(
            [
                "mean",
                "std",
            ]
        )
    )

    # Flatten MultiIndex columns.
    grouped.columns = [
        f"{feature}_{stat}"
        for feature, stat
        in grouped.columns
    ]

    grouped = (
        grouped
        .reset_index()
    )

    # Add recording counts.
    counts = (
        record_df
        .groupby(
            [
                "split",
                "patient_id",
            ]
        )
        .size()
        .reset_index(
            name="num_recordings"
        )
    )

    grouped = grouped.merge(
        counts,
        on=[
            "split",
            "patient_id",
        ],
        how="left",
    )

    # Add class distribution per participant.
    class_counts = pd.crosstab(
        [
            record_df["split"],
            record_df["patient_id"],
        ],
        record_df[
            "acoustic_class"
        ],
    ).reset_index()

    for class_name in [
        "normal",
        "wheeze",
        "crackle",
        "wheeze_crackle",
    ]:

        if class_name not in (
            class_counts.columns
        ):

            class_counts[
                class_name
            ] = 0

    class_counts = (
        class_counts
        .rename(
            columns={
                "normal":
                    "normal_count",

                "wheeze":
                    "wheeze_count",

                "crackle":
                    "crackle_count",

                "wheeze_crackle":
                    "wheeze_crackle_count",
            }
        )
    )

    grouped = grouped.merge(
        class_counts[
            [
                "split",
                "patient_id",
                "normal_count",
                "wheeze_count",
                "crackle_count",
                "wheeze_crackle_count",
            ]
        ],
        on=[
            "split",
            "patient_id",
        ],
        how="left",
    )

    return grouped


# ============================================================
# SPLIT-LEVEL SUMMARY
# ============================================================

def summarize_splits(
    record_df
):

    feature_columns = [
        column
        for column in record_df.columns
        if column not in {
            "dataset_index",
            "patient_id",
            "split",
            "acoustic_class",
            "mel_path",
        }
    ]

    rows = []

    for split in [
        "train",
        "validation",
        "test",
    ]:

        subset = record_df[
            record_df["split"]
            ==
            split
        ]

        if subset.empty:

            continue

        row = {

            "split":
                split,

            "recordings":
                len(subset),

            "participants":
                subset[
                    "patient_id"
                ].nunique(),
        }

        for feature in feature_columns:

            values = subset[
                feature
            ].to_numpy(
                dtype=np.float64
            )

            row[
                f"{feature}_mean"
            ] = float(
                np.mean(values)
            )

            row[
                f"{feature}_std"
            ] = float(
                np.std(values)
            )

            row[
                f"{feature}_median"
            ] = float(
                np.median(values)
            )

        rows.append(
            row
        )

    return pd.DataFrame(
        rows
    )


# ============================================================
# HARD VS BETTER TEST PARTICIPANTS
# ============================================================

def summarize_hard_vs_better(
    participant_df
):

    test_df = participant_df[
        participant_df["split"]
        ==
        "test"
    ].copy()

    test_df[
        "group"
    ] = "other_test"

    test_df.loc[
        test_df[
            "patient_id"
        ].isin(
            HARD_TEST_PARTICIPANTS
        ),
        "group",
    ] = "hard_test"

    test_df.loc[
        test_df[
            "patient_id"
        ].isin(
            BETTER_TEST_PARTICIPANTS
        ),
        "group",
    ] = "better_test"

    groups = []

    numeric_columns = [
        column
        for column in test_df.columns
        if column not in {
            "split",
            "patient_id",
            "group",
        }
        and np.issubdtype(
            test_df[column].dtype,
            np.number,
        )
    ]

    for group_name in [
        "hard_test",
        "better_test",
        "other_test",
    ]:

        subset = test_df[
            test_df["group"]
            ==
            group_name
        ]

        if subset.empty:

            continue

        row = {

            "group":
                group_name,

            "participants":
                int(
                    subset[
                        "patient_id"
                    ].nunique()
                ),

            "mean_recordings_per_participant":
                float(
                    subset[
                        "num_recordings"
                    ].mean()
                ),
        }

        for column in numeric_columns:

            row[
                column
            ] = float(
                subset[
                    column
                ].mean()
            )

        groups.append(
            row
        )

    return pd.DataFrame(
        groups
    )


# ============================================================
# PRINT SPLIT COMPARISON
# ============================================================

def print_split_comparison(
    split_summary
):

    print()
    print(
        "=" * 70
    )

    print(
        "TRAIN / VALIDATION / TEST ACOUSTIC SUMMARY"
    )

    print(
        "=" * 70
    )

    important_features = [
        "mel_mean_mean",
        "mel_std_mean",
        "mel_rms_mean",
        "low_band_ratio_mean",
        "mid_band_ratio_mean",
        "high_band_ratio_mean",
        "mel_centroid_mean",
        "mel_bandwidth_mean",
        "mel_rolloff_85_mean",
        "mel_spectral_flatness_mean",
        "temporal_difference_mean",
        "temporal_energy_std_mean",
    ]

    available = [
        feature
        for feature in important_features
        if feature in split_summary.columns
    ]

    print()

    print(
        split_summary[
            [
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
# PRINT HARD VS BETTER
# ============================================================

def print_hard_vs_better(
    summary
):

    print()
    print(
        "=" * 70
    )

    print(
        "HARD TEST VS BETTER TEST PARTICIPANTS"
    )

    print(
        "=" * 70
    )

    if summary.empty:

        print(
            "No matching participant groups found."
        )

        return

    print()

    important_features = [
        "mel_mean_mean",
        "mel_std_mean",
        "mel_rms_mean",
        "low_band_ratio_mean",
        "mid_band_ratio_mean",
        "high_band_ratio_mean",
        "mel_centroid_mean",
        "mel_bandwidth_mean",
        "mel_rolloff_85_mean",
        "mel_spectral_flatness_mean",
        "temporal_difference_mean",
        "temporal_energy_std_mean",
    ]

    available = [
        feature
        for feature in important_features
        if feature in summary.columns
    ]

    columns = [
        "group",
        "participants",
        "mean_recordings_per_participant",
    ] + available

    print(
        summary[
            columns
        ].to_string(
            index=False,
            float_format=lambda x:
            f"{x:.6f}",
        )
    )


# ============================================================
# PRINT TEST PARTICIPANT DETAILS
# ============================================================

def print_test_participant_details(
    participant_df
):

    test_df = participant_df[
        participant_df["split"]
        ==
        "test"
    ].copy()

    test_df[
        "group"
    ] = "other_test"

    test_df.loc[
        test_df[
            "patient_id"
        ].isin(
            HARD_TEST_PARTICIPANTS
        ),
        "group",
    ] = "hard_test"

    test_df.loc[
        test_df[
            "patient_id"
        ].isin(
            BETTER_TEST_PARTICIPANTS
        ),
        "group",
    ] = "better_test"

    important_columns = [
        "patient_id",
        "group",
        "num_recordings",

        "mel_mean_mean",
        "mel_std_mean",
        "mel_rms_mean",

        "low_band_ratio_mean",
        "mid_band_ratio_mean",
        "high_band_ratio_mean",

        "mel_centroid_mean",
        "mel_bandwidth_mean",
        "mel_rolloff_85_mean",

        "mel_spectral_flatness_mean",
        "temporal_difference_mean",
        "temporal_energy_std_mean",
    ]

    available = [
        column
        for column in important_columns
        if column in test_df.columns
    ]

    print()
    print(
        "=" * 70
    )

    print(
        "TEST PARTICIPANT ACOUSTIC PROFILES"
    )

    print(
        "=" * 70
    )

    print()

    print(
        test_df[
            available
        ]
        .sort_values(
            [
                "group",
                "patient_id",
            ]
        )
        .to_string(
            index=False,
            float_format=lambda x:
            f"{x:.5f}",
        )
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
        "ICBHI PARTICIPANT DOMAIN-SHIFT ANALYSIS"
    )

    print(
        "=" * 70
    )

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    # --------------------------------------------------------
    # Load manifest
    # --------------------------------------------------------

    df = load_manifest()

    # --------------------------------------------------------
    # Analyze all records
    # --------------------------------------------------------

    record_df = (
        analyze_records(
            df
        )
    )

    # --------------------------------------------------------
    # Aggregate participants
    # --------------------------------------------------------

    print()
    print(
        "=" * 70
    )

    print(
        "AGGREGATING PARTICIPANT-LEVEL FEATURES"
    )

    print(
        "=" * 70
    )

    participant_df = (
        aggregate_participants(
            record_df
        )
    )

    print(
        f"Participants analyzed: "
        f"{len(participant_df):,}"
    )

    # --------------------------------------------------------
    # Split summary
    # --------------------------------------------------------

    split_summary = (
        summarize_splits(
            record_df
        )
    )

    # --------------------------------------------------------
    # Hard vs better
    # --------------------------------------------------------

    hard_vs_better = (
        summarize_hard_vs_better(
            participant_df
        )
    )

    # --------------------------------------------------------
    # Print reports
    # --------------------------------------------------------

    print_split_comparison(
        split_summary
    )

    print_hard_vs_better(
        hard_vs_better
    )

    print_test_participant_details(
        participant_df
    )

    # --------------------------------------------------------
    # Save CSVs
    # --------------------------------------------------------

    record_df.to_csv(
        RECORD_STATS_CSV,
        index=False,
    )

    participant_df.to_csv(
        PARTICIPANT_STATS_CSV,
        index=False,
    )

    split_summary.to_csv(
        SPLIT_SUMMARY_CSV,
        index=False,
    )

    hard_vs_better.to_csv(
        HARD_VS_BETTER_CSV,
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
        "DOMAIN-SHIFT ANALYSIS COMPLETE"
    )

    print(
        "=" * 70
    )

    print()
    print(
        "Record-level statistics:"
    )

    print(
        RECORD_STATS_CSV
    )

    print()
    print(
        "Participant statistics:"
    )

    print(
        PARTICIPANT_STATS_CSV
    )

    print()
    print(
        "Split summary:"
    )

    print(
        SPLIT_SUMMARY_CSV
    )

    print()
    print(
        "Hard vs better summary:"
    )

    print(
        HARD_VS_BETTER_CSV
    )


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":

    main()