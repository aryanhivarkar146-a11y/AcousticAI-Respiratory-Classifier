from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split


# ============================================================
# PATHS
# ============================================================

MANIFEST = Path(
    r".\results\stage3_manifest.csv"
)

OUTPUT = Path(
    r".\results\stage3_split.csv"
)


# ============================================================
# SETTINGS
# ============================================================

RANDOM_SEED = 42

TRAIN_SIZE = 0.70
VALIDATION_SIZE = 0.15
TEST_SIZE = 0.15


# ============================================================
# LOAD MANIFEST
# ============================================================

print("Loading Stage 3 manifest...")

df = pd.read_csv(MANIFEST)

print(
    f"Total usable recordings: {len(df):,}"
)


# ============================================================
# CHECK LABELS
# ============================================================

required_columns = [
    "uuid",
    "mel_path",
    "consensus_label",
    "label",
]

missing = [
    column
    for column in required_columns
    if column not in df.columns
]

if missing:
    raise ValueError(
        f"Missing columns: {missing}"
    )


print()
print("Overall label distribution:")
print(
    df["consensus_label"]
    .value_counts()
)


# ============================================================
# FIRST SPLIT
#
# 70% TRAIN
# 30% TEMPORARY
# ============================================================

train_df, temp_df = train_test_split(
    df,
    test_size=0.30,
    random_state=RANDOM_SEED,
    stratify=df["label"],
)


# ============================================================
# SECOND SPLIT
#
# TEMPORARY:
# 50% VALIDATION
# 50% TEST
#
# Therefore:
# 15% VALIDATION
# 15% TEST
# ============================================================

validation_df, test_df = train_test_split(
    temp_df,
    test_size=0.50,
    random_state=RANDOM_SEED,
    stratify=temp_df["label"],
)


# ============================================================
# ASSIGN SPLITS
# ============================================================

train_df = train_df.copy()
validation_df = validation_df.copy()
test_df = test_df.copy()

train_df["split"] = "train"
validation_df["split"] = "validation"
test_df["split"] = "test"


# ============================================================
# COMBINE
# ============================================================

result = pd.concat(
    [
        train_df,
        validation_df,
        test_df,
    ],
    ignore_index=True,
)


# ============================================================
# SHUFFLE
# ============================================================

result = result.sample(
    frac=1.0,
    random_state=RANDOM_SEED,
).reset_index(drop=True)


# ============================================================
# SAVE
# ============================================================

OUTPUT.parent.mkdir(
    parents=True,
    exist_ok=True,
)

result.to_csv(
    OUTPUT,
    index=False,
)


# ============================================================
# REPORT
# ============================================================

print()
print("=" * 60)
print("STAGE 3.2 DATASET SPLIT")
print("=" * 60)

print()
print("Split counts:")
print(
    result["split"]
    .value_counts()
)


print()
print("Label distribution by split:")

distribution = pd.crosstab(
    result["split"],
    result["consensus_label"],
)

print(distribution)


print()
print("Percentages:")

percentages = pd.crosstab(
    result["split"],
    result["consensus_label"],
    normalize="index",
) * 100

print(
    percentages.round(2)
)


print()
print("Saved to:")
print(OUTPUT)

print()
print(
    "IMPORTANT: This is a recording-level split."
)
print(
    "The public metadata does not provide an explicit"
)
print(
    "participant identifier, so participant-level leakage"
)
print(
    "cannot be completely ruled out."
)