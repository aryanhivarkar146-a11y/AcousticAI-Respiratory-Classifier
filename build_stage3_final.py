from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split


# ============================================================
# PATHS
# ============================================================

METADATA = Path(
    r".\coughvid_20211012\metadata_compiled.csv"
)

MEL_DIR = Path(
    r".\results\mels"
)

RESULTS_DIR = Path(
    r".\results"
)

FINAL_MANIFEST = RESULTS_DIR / "stage3_final_manifest.csv"
FINAL_SPLIT = RESULTS_DIR / "stage3_final_split.csv"


# ============================================================
# SETTINGS
# ============================================================

COUGH_THRESHOLD = 0.90

TEST_SIZE = 0.15
VALIDATION_SIZE = 0.15

RANDOM_STATE = 42


# ============================================================
# LOAD METADATA
# ============================================================

print("=" * 70)
print("BUILDING FINAL STAGE 3 DATASET")
print("=" * 70)

print()
print("Loading metadata...")

df = pd.read_csv(METADATA)

print(
    f"Total metadata rows: {len(df):,}"
)


# ============================================================
# NORMALIZE LABEL COLUMNS
# ============================================================

LABEL_COLUMNS = [
    "cough_type_1",
    "cough_type_2",
    "cough_type_3",
    "cough_type_4",
]

for column in LABEL_COLUMNS:

    df[column] = (
        df[column]
        .astype("string")
        .str.strip()
        .str.lower()
    )


# ============================================================
# CONSENSUS LABEL
# ============================================================

def consensus_label(row):

    labels = []

    for column in LABEL_COLUMNS:

        value = row[column]

        if pd.isna(value):
            continue

        if value in [
            "unknown",
            "can't tell",
            "cant tell",
        ]:
            continue

        if value in ["dry", "wet"]:
            labels.append(value)

    if not labels:
        return "unknown"

    # Require complete agreement.
    if len(set(labels)) == 1:
        return labels[0]

    return "disagreement"


df["consensus_label"] = df.apply(
    consensus_label,
    axis=1
)


# ============================================================
# COUGH CONFIDENCE
# ============================================================

df["cough_detected"] = pd.to_numeric(
    df["cough_detected"],
    errors="coerce"
)


# ============================================================
# FILTER
# ============================================================

df = df[
    df["cough_detected"] >= COUGH_THRESHOLD
].copy()

print()
print(
    f"After cough_detected >= {COUGH_THRESHOLD}: "
    f"{len(df):,}"
)


df = df[
    df["consensus_label"].isin(
        ["dry", "wet"]
    )
].copy()


print(
    f"Reliable dry/wet recordings: "
    f"{len(df):,}"
)


# ============================================================
# LABEL ENCODING
# ============================================================

df["label"] = (
    df["consensus_label"]
    .map(
        {
            "dry": 0,
            "wet": 1,
        }
    )
)


# ============================================================
# CHECK MEL FILES
# ============================================================

print()
print("Checking Mel files...")


def mel_exists(uuid):

    return (
        MEL_DIR
        / f"{uuid}_melspec.npy"
    ).exists()


df["mel_path"] = df["uuid"].astype(str).apply(
    lambda uuid:
        str(
            MEL_DIR
            / f"{uuid}_melspec.npy"
        )
)


df["mel_exists"] = df["uuid"].astype(str).apply(
    mel_exists
)


available = df[
    df["mel_exists"]
].copy()

missing = df[
    ~df["mel_exists"]
].copy()


print()
print(
    f"Reliable recordings:     {len(df):,}"
)

print(
    f"Mel available:            {len(available):,}"
)

print(
    f"Mel missing:              {len(missing):,}"
)


# ============================================================
# SAVE FINAL MANIFEST
# ============================================================

available = available[
    [
        "uuid",
        "cough_detected",
        "consensus_label",
        "label",
        "mel_path",
    ]
].copy()


available.to_csv(
    FINAL_MANIFEST,
    index=False
)


# ============================================================
# STRATIFIED TRAIN / VALIDATION / TEST SPLIT
# ============================================================

print()
print("Creating stratified split...")


train_df, temp_df = train_test_split(
    available,
    test_size=TEST_SIZE + VALIDATION_SIZE,
    random_state=RANDOM_STATE,
    stratify=available["label"],
)


# temp contains 30%.
# Split it 50/50 -> 15% validation / 15% test.

validation_df, test_df = train_test_split(
    temp_df,
    test_size=0.5,
    random_state=RANDOM_STATE,
    stratify=temp_df["label"],
)


train_df = train_df.copy()
validation_df = validation_df.copy()
test_df = test_df.copy()


train_df["split"] = "train"
validation_df["split"] = "validation"
test_df["split"] = "test"


final_split = pd.concat(
    [
        train_df,
        validation_df,
        test_df,
    ],
    ignore_index=True,
)


# Shuffle final manifest
final_split = final_split.sample(
    frac=1,
    random_state=RANDOM_STATE
).reset_index(drop=True)


final_split.to_csv(
    FINAL_SPLIT,
    index=False
)


# ============================================================
# SUMMARY
# ============================================================

print()
print("=" * 70)
print("FINAL STAGE 3 DATASET")
print("=" * 70)

print()

print(
    f"Total usable recordings: "
    f"{len(final_split):,}"
)

print()

print("Split counts:")

print(
    final_split["split"]
    .value_counts()
)


print()
print("Label counts:")

print(
    final_split[
        "consensus_label"
    ].value_counts()
)


print()
print("Label distribution by split:")

print(
    pd.crosstab(
        final_split["split"],
        final_split["consensus_label"]
    )
)


print()
print("=" * 70)

print(
    "Saved final manifest:"
)

print(
    FINAL_MANIFEST
)

print()

print(
    "Saved final split:"
)

print(
    FINAL_SPLIT
)

print()
print("Stage 3 final dataset is ready.")