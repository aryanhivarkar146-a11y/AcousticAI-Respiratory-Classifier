from pathlib import Path
import subprocess
import pandas as pd
import numpy as np
import librosa


# ============================================================
# PATHS
# ============================================================

METADATA = Path(
    r".\coughvid_20211012\metadata_compiled.csv"
)

AUDIO_ROOT = Path(
    r".\coughvid_20211012"
)

WAV_OUTPUT = Path(
    r".\prepared_wav"
)

MEL_OUTPUT = Path(
    r".\results\mels"
)

OUTPUT_DIR = Path(
    r".\results"
)


# ============================================================
# SETTINGS
# ============================================================

COUGH_THRESHOLD = 0.90

TARGET_SR = 22050

N_MELS = 128
N_FFT = 2048
HOP_LENGTH = 512


# ============================================================
# DIRECTORIES
# ============================================================

WAV_OUTPUT.mkdir(
    parents=True,
    exist_ok=True
)

MEL_OUTPUT.mkdir(
    parents=True,
    exist_ok=True
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# ============================================================
# LOAD METADATA
# ============================================================

print("=" * 70)
print("RECOVER MISSING STAGE 3 MEL FILES")
print("=" * 70)

print()
print("Loading metadata...")

df = pd.read_csv(
    METADATA
)

print(
    f"Total metadata rows: {len(df):,}"
)


# ============================================================
# NORMALIZE COUGH TYPE LABELS
# ============================================================

ANNOTATION_COLUMNS = [
    "cough_type_1",
    "cough_type_2",
    "cough_type_3",
    "cough_type_4",
]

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

        if value in [
            "unknown",
            "can't tell",
            "cant tell",
        ]:
            continue

        if value in [
            "dry",
            "wet",
        ]:
            labels.append(value)


    if len(labels) == 0:

        return "unknown"


    if len(set(labels)) == 1:

        return labels[0]


    return "disagreement"


df["consensus_label"] = df.apply(
    make_consensus,
    axis=1
)


# ============================================================
# COUGH CONFIDENCE FILTER
# ============================================================

df["cough_detected"] = pd.to_numeric(
    df["cough_detected"],
    errors="coerce"
)


df = df[
    df["cough_detected"]
    >= COUGH_THRESHOLD
].copy()


print()
print(
    f"After cough confidence >= "
    f"{COUGH_THRESHOLD}: {len(df):,}"
)


# ============================================================
# KEEP ONLY RELIABLE DRY/WET LABELS
# ============================================================

df = df[
    df["consensus_label"].isin(
        ["dry", "wet"]
    )
].copy()


print(
    f"Reliable dry/wet recordings: "
    f"{len(df):,}"
)


print()
print(
    df["consensus_label"]
    .value_counts()
)


# ============================================================
# FIND AUDIO FILE
# ============================================================

print()
print(
    "Building audio inventory..."
)

print(
    "This may take some time."
)


# Build an index of available audio files ONCE.
# This is much faster than searching the entire
# 4 GB directory separately for every UUID.

audio_index = {}

audio_extensions = {
    ".webm",
    ".ogg",
    ".wav",
}


print(
    "Scanning audio files..."
)


audio_files = []

for extension in audio_extensions:

    audio_files.extend(
        AUDIO_ROOT.rglob(
            f"*{extension}"
        )
    )


print(
    f"Audio files discovered: "
    f"{len(audio_files):,}"
)


for path in audio_files:

    uuid = path.stem

    if uuid not in audio_index:

        audio_index[uuid] = path


print(
    f"Unique audio UUIDs indexed: "
    f"{len(audio_index):,}"
)


# ============================================================
# DETERMINE WHICH MEL FILES EXIST
# ============================================================

existing = 0
source_available = 0
source_missing = 0

recovery_rows = []


for _, row in df.iterrows():

    uuid = str(
        row["uuid"]
    )


    mel_path = (
        MEL_OUTPUT
        / f"{uuid}_melspec.npy"
    )


    if mel_path.exists():

        existing += 1

        status = "already_exists"

        source = audio_index.get(
            uuid
        )

    else:

        source = audio_index.get(
            uuid
        )


        if source is None:

            source_missing += 1

            status = "source_missing"

        else:

            source_available += 1

            status = "ready"


    recovery_rows.append(
        {
            "uuid": uuid,
            "source": (
                str(source)
                if source is not None
                else ""
            ),
            "mel_path": str(
                mel_path
            ),
            "consensus_label":
                row["consensus_label"],
            "label":
                0
                if row["consensus_label"]
                == "dry"
                else 1,
            "cough_detected":
                row["cough_detected"],
            "status":
                status,
        }
    )


# ============================================================
# SAVE RECOVERY INVENTORY
# ============================================================

inventory = pd.DataFrame(
    recovery_rows
)


inventory_path = (
    OUTPUT_DIR
    / "stage3_recovery_inventory.csv"
)


inventory.to_csv(
    inventory_path,
    index=False
)


# ============================================================
# SUMMARY
# ============================================================

print()
print("=" * 70)
print("RECOVERY INVENTORY")
print("=" * 70)

print()

print(
    f"Reliable labeled recordings: "
    f"{len(df):,}"
)

print(
    f"Mel files already exist:      "
    f"{existing:,}"
)

print(
    f"Missing Mel + source found:   "
    f"{source_available:,}"
)

print(
    f"Missing Mel + source missing: "
    f"{source_missing:,}"
)

print()

print(
    "Inventory saved to:"
)

print(
    inventory_path
)

print()

print(
    "NO AUDIO HAS BEEN CONVERTED YET."
)

print(
    "This was only an inventory scan."
)