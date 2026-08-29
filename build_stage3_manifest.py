import pandas as pd
from pathlib import Path


# ============================================================
# PATHS
# ============================================================

METADATA = Path(
    r".\coughvid_20211012\metadata_compiled.csv"
)

MEL_DIR = Path(
    r".\results\mels"
)

OUTPUT = Path(
    r".\results\stage3_manifest.csv"
)


# ============================================================
# SETTINGS
# ============================================================

ANNOTATION_COLUMNS = [
    "cough_type_1",
    "cough_type_2",
    "cough_type_3",
    "cough_type_4",
]


# ============================================================
# LOAD DATA
# ============================================================

print("Loading metadata...")

df = pd.read_csv(METADATA)

print(f"Total metadata rows: {len(df):,}")


# ============================================================
# CHECK REQUIRED COLUMNS
# ============================================================

required = ["uuid"] + ANNOTATION_COLUMNS

missing = [
    column
    for column in required
    if column not in df.columns
]

if missing:
    raise ValueError(
        f"Missing required columns: {missing}"
    )


# ============================================================
# NORMALIZE LABELS
# ============================================================

for column in ANNOTATION_COLUMNS:

    df[column] = (
        df[column]
        .astype("string")
        .str.strip()
        .str.lower()
    )


# ============================================================
# CREATE CONSENSUS LABEL
# ============================================================

def make_consensus(row):

    labels = []

    for column in ANNOTATION_COLUMNS:

        value = row[column]

        if pd.isna(value):
            continue

        if value in ["unknown", "can't tell", "cant tell"]:
            continue

        if value in ["dry", "wet"]:
            labels.append(value)

    # No usable expert labels
    if len(labels) == 0:
        return "unknown"

    # All usable labels agree
    if len(set(labels)) == 1:
        return labels[0]

    # Experts disagree
    return "disagreement"


df["consensus_label"] = df.apply(
    make_consensus,
    axis=1,
)


# ============================================================
# LABEL COUNTS
# ============================================================

print()
print("=" * 60)
print("CONSENSUS LABEL COUNTS")
print("=" * 60)

print(
    df["consensus_label"].value_counts(
        dropna=False
    )
)


# ============================================================
# KEEP ONLY CLEAN LABELS
# ============================================================

clean = df[
    df["consensus_label"].isin(
        ["dry", "wet"]
    )
].copy()

print()
print(
    f"Clean dry/wet recordings: "
    f"{len(clean):,}"
)


# ============================================================
# FIND MEL SPECTROGRAM
# ============================================================

def find_mel(uuid):

    path = MEL_DIR / f"{uuid}_melspec.npy"

    if path.exists():
        return str(path)

    return None


clean["mel_path"] = clean["uuid"].apply(
    find_mel
)


# ============================================================
# REMOVE RECORDINGS WITHOUT MEL FILE
# ============================================================

before = len(clean)

clean = clean[
    clean["mel_path"].notna()
].copy()

missing_mels = before - len(clean)

print(
    f"Missing Mel files: "
    f"{missing_mels:,}"
)


# ============================================================
# NUMERIC LABEL
# ============================================================

clean["label"] = (
    clean["consensus_label"]
    .map({
        "dry": 0,
        "wet": 1,
    })
)


# ============================================================
# SAVE MANIFEST
# ============================================================

OUTPUT.parent.mkdir(
    parents=True,
    exist_ok=True,
)

manifest_columns = [
    "uuid",
    "mel_path",
    "consensus_label",
    "label",
    "cough_detected",
    "age",
    "gender",
]


# Keep only columns that actually exist
manifest_columns = [
    column
    for column in manifest_columns
    if column in clean.columns
]


clean[
    manifest_columns
].to_csv(
    OUTPUT,
    index=False,
)


# ============================================================
# FINAL SUMMARY
# ============================================================

print()
print("=" * 60)
print("STAGE 3.1 SUMMARY")
print("=" * 60)

print(
    f"Total metadata rows:       {len(df):,}"
)

print(
    f"Clean dry/wet labels:      {len(clean):,}"
)

print(
    f"Dry:                       "
    f"{(clean['consensus_label'] == 'dry').sum():,}"
)

print(
    f"Wet:                       "
    f"{(clean['consensus_label'] == 'wet').sum():,}"
)

print()
print(
    f"Manifest saved to:\n"
    f"{OUTPUT}"
)