from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split


# ============================================================
# COSWARA PARTICIPANT-LEVEL SPLIT
# ============================================================

INPUT_MANIFEST = Path(
    r".\results\option_b\manifests"
    r"\coswara_cough_clean_manifest.csv"
)

OUTPUT_MANIFEST = Path(
    r".\results\option_b\manifests"
    r"\coswara_cough_manifest_split.csv"
)


RANDOM_STATE = 42


print("=" * 70)
print("COSWARA PARTICIPANT-LEVEL SPLIT")
print("=" * 70)


# ============================================================
# LOAD MANIFEST
# ============================================================

if not INPUT_MANIFEST.exists():

    raise FileNotFoundError(
        f"Manifest not found:\n{INPUT_MANIFEST}"
    )


df = pd.read_csv(
    INPUT_MANIFEST
)


print()
print(
    f"Total recordings: {len(df):,}"
)

print(
    f"Unique participants: "
    f"{df['participant_id'].nunique():,}"
)


# ============================================================
# PARTICIPANT TABLE
# ============================================================

participants = (
    df[
        ["participant_id"]
    ]
    .drop_duplicates()
    .reset_index(drop=True)
)


print()
print(
    f"Participants available for splitting: "
    f"{len(participants):,}"
)


# ============================================================
# FIRST SPLIT
#
# 70% TRAIN
# 30% TEMPORARY
# ============================================================

train_participants, temp_participants = train_test_split(
    participants,
    test_size=0.30,
    random_state=RANDOM_STATE,
    shuffle=True,
)


# ============================================================
# SECOND SPLIT
#
# TEMPORARY:
#   15% VALIDATION
#   15% TEST
#
# Since temporary = 30%, split it 50/50.
# ============================================================

validation_participants, test_participants = train_test_split(
    temp_participants,
    test_size=0.50,
    random_state=RANDOM_STATE,
    shuffle=True,
)


# ============================================================
# CREATE PARTICIPANT → SPLIT MAPPING
# ============================================================

train_ids = set(
    train_participants[
        "participant_id"
    ]
)

validation_ids = set(
    validation_participants[
        "participant_id"
    ]
)

test_ids = set(
    test_participants[
        "participant_id"
    ]
)


def assign_split(participant_id):

    if participant_id in train_ids:
        return "train"

    if participant_id in validation_ids:
        return "validation"

    if participant_id in test_ids:
        return "test"

    raise ValueError(
        f"Participant not assigned: {participant_id}"
    )


df["split"] = df[
    "participant_id"
].apply(assign_split)


# ============================================================
# PATIENT LEAKAGE CHECK
# ============================================================

train_set = set(
    df.loc[
        df["split"] == "train",
        "participant_id"
    ]
)

validation_set = set(
    df.loc[
        df["split"] == "validation",
        "participant_id"
    ]
)

test_set = set(
    df.loc[
        df["split"] == "test",
        "participant_id"
    ]
)


train_validation_overlap = (
    train_set & validation_set
)

train_test_overlap = (
    train_set & test_set
)

validation_test_overlap = (
    validation_set & test_set
)


# ============================================================
# SPLIT SUMMARY
# ============================================================

print()
print("=" * 70)
print("SPLIT SUMMARY")
print("=" * 70)


for split_name in [
    "train",
    "validation",
    "test",
]:

    subset = df[
        df["split"] == split_name
    ]

    unique_participants = subset[
        "participant_id"
    ].nunique()

    print()
    print(
        split_name.upper()
    )

    print(
        f"Participants: "
        f"{unique_participants:,}"
    )

    print(
        f"Recordings: "
        f"{len(subset):,}"
    )

    print()
    print(
        subset[
            "audio_type"
        ].value_counts()
    )


# ============================================================
# LEAKAGE CHECK
# ============================================================

print()
print("=" * 70)
print("PARTICIPANT LEAKAGE CHECK")
print("=" * 70)

print(
    f"Train ∩ Validation: "
    f"{len(train_validation_overlap)}"
)

print(
    f"Train ∩ Test: "
    f"{len(train_test_overlap)}"
)

print(
    f"Validation ∩ Test: "
    f"{len(validation_test_overlap)}"
)


if (
    train_validation_overlap
    or train_test_overlap
    or validation_test_overlap
):

    raise RuntimeError(
        "PARTICIPANT LEAKAGE DETECTED!"
    )


# ============================================================
# CHECK ALL PARTICIPANTS ASSIGNED
# ============================================================

all_assigned = (
    train_set
    | validation_set
    | test_set
)

all_participants = set(
    df["participant_id"]
)


print()
print("=" * 70)
print("PARTICIPANT ASSIGNMENT CHECK")
print("=" * 70)

print(
    f"Total participants: "
    f"{len(all_participants):,}"
)

print(
    f"Assigned participants: "
    f"{len(all_assigned):,}"
)


if all_assigned != all_participants:

    missing = (
        all_participants
        - all_assigned
    )

    raise RuntimeError(
        f"Unassigned participants: {missing}"
    )


# ============================================================
# SAVE
# ============================================================

OUTPUT_MANIFEST.parent.mkdir(
    parents=True,
    exist_ok=True
)


df.to_csv(
    OUTPUT_MANIFEST,
    index=False
)


print()
print("=" * 70)
print("COSWARA SPLIT COMPLETE")
print("=" * 70)

print()
print(
    "Saved to:"
)

print(
    OUTPUT_MANIFEST
)