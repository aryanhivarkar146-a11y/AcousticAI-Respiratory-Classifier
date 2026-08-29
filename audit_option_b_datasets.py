from pathlib import Path

import numpy as np
import pandas as pd


# ============================================================
# PATHS
# ============================================================

ICBHI_MANIFEST = Path(
    r".\results\option_b\manifests"
    r"\icbhi_mel_manifest.csv"
)

COSWARA_MANIFEST = Path(
    r".\results\option_b\manifests"
    r"\coswara_mel_manifest.csv"
)


# ============================================================
# SETTINGS
# ============================================================

EXPECTED_SHAPE = (128, 188)


# ============================================================
# HELPERS
# ============================================================

def check_manifest(
    name,
    manifest_path,
    mel_column,
    participant_column,
    split_column,
    label_column,
):
    print()
    print("=" * 70)
    print(f"{name} DATASET AUDIT")
    print("=" * 70)

    if not manifest_path.exists():
        raise FileNotFoundError(
            f"Manifest not found:\n{manifest_path}"
        )

    df = pd.read_csv(
        manifest_path
    )

    print()
    print(f"Manifest rows: {len(df):,}")
    print(
        f"Unique participants: "
        f"{df[participant_column].nunique():,}"
    )

    # --------------------------------------------------------
    # Required columns
    # --------------------------------------------------------

    required = {
        participant_column,
        split_column,
        mel_column,
        label_column,
    }

    missing_columns = (
        required - set(df.columns)
    )

    print()
    print("Required column check:")
    print(
        "PASS"
        if not missing_columns
        else f"FAIL: {missing_columns}"
    )

    if missing_columns:
        raise RuntimeError(
            f"Missing columns: {missing_columns}"
        )

    # --------------------------------------------------------
    # Missing Mel files
    # --------------------------------------------------------

    missing_mels = []

    for path in df[mel_column]:

        if not Path(path).exists():
            missing_mels.append(path)

    print()
    print(
        f"Missing Mel files: "
        f"{len(missing_mels):,}"
    )

    # --------------------------------------------------------
    # Split distribution
    # --------------------------------------------------------

    print()
    print("Split distribution:")
    print(
        df[split_column].value_counts()
    )

    # --------------------------------------------------------
    # Participant counts by split
    # --------------------------------------------------------

    print()
    print("Participants by split:")

    participant_counts = (
        df.groupby(split_column)[
            participant_column
        ]
        .nunique()
    )

    print(
        participant_counts
    )

    # --------------------------------------------------------
    # Participant leakage
    # --------------------------------------------------------

    train = set(
        df.loc[
            df[split_column] == "train",
            participant_column,
        ]
    )

    validation = set(
        df.loc[
            df[split_column] == "validation",
            participant_column,
        ]
    )

    test = set(
        df.loc[
            df[split_column] == "test",
            participant_column,
        ]
    )

    print()
    print("Participant leakage:")

    print(
        f"Train ∩ Validation: "
        f"{len(train & validation)}"
    )

    print(
        f"Train ∩ Test: "
        f"{len(train & test)}"
    )

    print(
        f"Validation ∩ Test: "
        f"{len(validation & test)}"
    )

    # --------------------------------------------------------
    # Label distribution
    # --------------------------------------------------------

    print()
    print("Label distribution:")

    print(
        df[label_column].value_counts(
            dropna=False
        )
    )

    # --------------------------------------------------------
    # Mel shape / dtype / numerical validity
    # --------------------------------------------------------

    shape_counts = {}
    dtype_counts = {}

    nan_count = 0
    inf_count = 0
    wrong_shape = []

    sample_min = None
    sample_max = None

    checked = 0

    for path in df[mel_column]:

        path = Path(path)

        if not path.exists():
            continue

        try:

            mel = np.load(
                path
            )

            checked += 1

            shape = tuple(
                mel.shape
            )

            shape_counts[shape] = (
                shape_counts.get(
                    shape,
                    0
                ) + 1
            )

            dtype = str(
                mel.dtype
            )

            dtype_counts[dtype] = (
                dtype_counts.get(
                    dtype,
                    0
                ) + 1
            )

            if shape != EXPECTED_SHAPE:

                wrong_shape.append(
                    (
                        str(path),
                        shape,
                    )
                )

            if not np.isfinite(
                mel
            ).all():

                if np.isnan(
                    mel
                ).any():

                    nan_count += 1

                if np.isinf(
                    mel
                ).any():

                    inf_count += 1

            current_min = float(
                np.min(mel)
            )

            current_max = float(
                np.max(mel)
            )

            if sample_min is None:

                sample_min = current_min
                sample_max = current_max

            else:

                sample_min = min(
                    sample_min,
                    current_min
                )

                sample_max = max(
                    sample_max,
                    current_max
                )

        except Exception as error:

            print(
                f"ERROR reading Mel: "
                f"{path}"
            )

            print(error)

    print()
    print("Mel files checked:")
    print(
        f"{checked:,}"
    )

    print()
    print("Mel shapes:")
    print(
        shape_counts
    )

    print()
    print("Mel dtypes:")
    print(
        dtype_counts
    )

    print()
    print(
        f"Wrong-shape files: "
        f"{len(wrong_shape):,}"
    )

    print(
        f"Files containing NaN: "
        f"{nan_count:,}"
    )

    print(
        f"Files containing Inf: "
        f"{inf_count:,}"
    )

    print()
    print(
        f"Global minimum encountered: "
        f"{sample_min}"
    )

    print(
        f"Global maximum encountered: "
        f"{sample_max}"
    )

    return df


# ============================================================
# ICBHI
# ============================================================

icbhi = check_manifest(
    name="ICBHI",
    manifest_path=ICBHI_MANIFEST,
    mel_column="mel_path",
    participant_column="patient_id",
    split_column="split",
    label_column="acoustic_class",
)


# ============================================================
# COSWARA
# ============================================================

coswara = check_manifest(
    name="COSWARA",
    manifest_path=COSWARA_MANIFEST,
    mel_column="mel_path",
    participant_column="participant_id",
    split_column="split",
    label_column="audio_type",
)


# ============================================================
# CROSS-DATASET SUMMARY
# ============================================================

print()
print("=" * 70)
print("OPTION B — CROSS-DATASET SUMMARY")
print("=" * 70)

print()
print(
    f"ICBHI samples: "
    f"{len(icbhi):,}"
)

print(
    f"Coswara samples: "
    f"{len(coswara):,}"
)

print(
    f"Combined acoustic samples: "
    f"{len(icbhi) + len(coswara):,}"
)


# ============================================================
# FINAL STATUS
# ============================================================

print()
print("=" * 70)
print("AUDIT COMPLETE")
print("=" * 70)

print()
print(
    "If all counts are zero for missing files, "
    "wrong shapes, NaN, Inf, and leakage, "
    "the datasets are ready for model construction."
)