import pandas as pd


# ============================================================
# LOAD COUGHVID METADATA
# ============================================================

METADATA = r".\coughvid_20211012\metadata_compiled.csv"

df = pd.read_csv(METADATA)

print("=" * 70)
print("OPTION B — RECORDING-LEVEL ACOUSTIC CONSENSUS")
print("=" * 70)

print()
print(f"Total metadata rows: {len(df):,}")


# ============================================================
# SETTINGS
# ============================================================

ANNOTATION_GROUPS = {
    "wheezing": [
        "wheezing_1",
        "wheezing_2",
        "wheezing_3",
        "wheezing_4",
    ],
    "stridor": [
        "stridor_1",
        "stridor_2",
        "stridor_3",
        "stridor_4",
    ],
    "choking": [
        "choking_1",
        "choking_2",
        "choking_3",
        "choking_4",
    ],
    "congestion": [
        "congestion_1",
        "congestion_2",
        "congestion_3",
        "congestion_4",
    ],
}


# ============================================================
# NORMALIZE BOOLEAN VALUES
# ============================================================

def normalize_value(value):

    if pd.isna(value):
        return None

    if isinstance(value, bool):
        return value

    value = str(value).strip().lower()

    if value == "true":
        return True

    if value == "false":
        return False

    return None


# ============================================================
# RECORDING-LEVEL CONSENSUS
# ============================================================

def get_consensus(row, columns):

    values = []

    for column in columns:

        value = normalize_value(row[column])

        if value is not None:
            values.append(value)

    # No usable annotations
    if len(values) == 0:
        return "unknown"

    # All available annotations agree
    if all(value is True for value in values):
        return "positive"

    if all(value is False for value in values):
        return "negative"

    # Annotators disagree
    return "disagreement"


# ============================================================
# CREATE CONSENSUS COLUMNS
# ============================================================

for feature, columns in ANNOTATION_GROUPS.items():

    consensus_column = f"{feature}_consensus"

    df[consensus_column] = df.apply(
        lambda row: get_consensus(row, columns),
        axis=1,
    )


# ============================================================
# SUMMARY
# ============================================================

for feature in ANNOTATION_GROUPS:

    column = f"{feature}_consensus"

    print()
    print("=" * 70)
    print(feature.upper())
    print("=" * 70)

    print(
        df[column]
        .value_counts()
    )


# ============================================================
# POSITIVE / NEGATIVE / UNKNOWN COUNTS
# ============================================================

print()
print("=" * 70)
print("SUMMARY TABLE")
print("=" * 70)

summary = []

for feature in ANNOTATION_GROUPS:

    column = f"{feature}_consensus"

    counts = df[column].value_counts()

    summary.append(
        {
            "feature": feature,
            "positive": counts.get("positive", 0),
            "negative": counts.get("negative", 0),
            "disagreement": counts.get("disagreement", 0),
            "unknown": counts.get("unknown", 0),
        }
    )

summary_df = pd.DataFrame(summary)

print()
print(summary_df.to_string(index=False))


# ============================================================
# OVERLAP BETWEEN POSITIVE ACOUSTIC FEATURES
# ============================================================

positive_columns = [
    f"{feature}_consensus"
    for feature in ANNOTATION_GROUPS
]

positive_mask = df[positive_columns].eq("positive")

print()
print("=" * 70)
print("POSITIVE FEATURE OVERLAP")
print("=" * 70)

overlap_counts = (
    positive_mask
    .sum(axis=1)
    .value_counts()
    .sort_index()
)

print()
print(
    "Number of positive acoustic features per recording:"
)

print(overlap_counts)


# ============================================================
# EXAMPLES WITH MULTIPLE POSITIVE FEATURES
# ============================================================

multi_positive = df[
    positive_mask.sum(axis=1) >= 2
].copy()

print()
print("=" * 70)
print("RECORDINGS WITH 2+ POSITIVE ACOUSTIC FEATURES")
print("=" * 70)

print(
    f"Recordings: {len(multi_positive):,}"
)


# ============================================================
# SAVE ANALYSIS
# ============================================================

OUTPUT = r".\results\option_b_acoustic_consensus.csv"

output_columns = (
    ["uuid"]
    + [
        f"{feature}_consensus"
        for feature in ANNOTATION_GROUPS
    ]
)

output_columns = [
    column
    for column in output_columns
    if column in df.columns
]

df[output_columns].to_csv(
    OUTPUT,
    index=False,
)

print()
print("=" * 70)
print("SAVED")
print("=" * 70)

print()
print(
    f"Consensus file:"
    f"\n{OUTPUT}"
)