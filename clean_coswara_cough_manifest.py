from pathlib import Path

import pandas as pd
import soundfile as sf


# ============================================================
# COSWARA COUGH MANIFEST CLEANING
# ============================================================

INPUT_MANIFEST = Path(
    r".\results\option_b\manifests\coswara_cough_manifest.csv"
)

OUTPUT_MANIFEST = Path(
    r".\results\option_b\manifests\coswara_cough_clean_manifest.csv"
)


print("=" * 70)
print("COSWARA COUGH MANIFEST CLEANING")
print("=" * 70)


# ============================================================
# LOAD MANIFEST
# ============================================================

if not INPUT_MANIFEST.exists():

    raise FileNotFoundError(
        f"Input manifest not found:\n{INPUT_MANIFEST}"
    )


df = pd.read_csv(
    INPUT_MANIFEST
)


print()
print(
    f"Input rows: {len(df):,}"
)

print(
    f"Unique participants: "
    f"{df['participant_id'].nunique():,}"
)


# ============================================================
# CHECK AUDIO FILES
# ============================================================

print()
print("=" * 70)
print("CHECKING AUDIO FILES")
print("=" * 70)


durations = []

missing_files = []

read_errors = []


for index, row in df.iterrows():

    audio_path = Path(
        row["audio_path"]
    )


    # --------------------------------------------------------
    # Check file exists
    # --------------------------------------------------------

    if not audio_path.exists():

        missing_files.append(
            {
                "index": index,
                "participant_id":
                    row["participant_id"],
                "audio_type":
                    row["audio_type"],
                "audio_path":
                    str(audio_path),
            }
        )

        durations.append(
            0.0
        )

        continue


    # --------------------------------------------------------
    # Read audio information
    # --------------------------------------------------------

    try:

        info = sf.info(
            audio_path
        )

        durations.append(
            float(info.duration)
        )

    except Exception as error:

        read_errors.append(
            {
                "index": index,
                "participant_id":
                    row["participant_id"],
                "audio_type":
                    row["audio_type"],
                "audio_path":
                    str(audio_path),
                "error":
                    str(error),
            }
        )

        durations.append(
            0.0
        )


df["duration"] = durations


# ============================================================
# QUALITY SUMMARY
# ============================================================

zero_duration = df[
    df["duration"] <= 0
].copy()


short_05 = df[
    df["duration"] < 0.5
].copy()


short_1 = df[
    df["duration"] < 1.0
].copy()


print()
print("=" * 70)
print("QUALITY SUMMARY")
print("=" * 70)

print(
    f"Total recordings: "
    f"{len(df):,}"
)

print(
    f"Missing files: "
    f"{len(missing_files):,}"
)

print(
    f"Read errors: "
    f"{len(read_errors):,}"
)

print(
    f"Zero-duration recordings: "
    f"{len(zero_duration):,}"
)

print(
    f"Recordings < 0.5 sec: "
    f"{len(short_05):,}"
)

print(
    f"Recordings < 1 sec: "
    f"{len(short_1):,}"
)


# ============================================================
# SHOW ZERO-DURATION RECORDINGS
# ============================================================

if len(zero_duration) > 0:

    print()
    print("=" * 70)
    print("ZERO-DURATION RECORDINGS")
    print("=" * 70)

    print(
        zero_duration[
            [
                "participant_id",
                "audio_type",
                "audio_path",
                "duration",
            ]
        ].to_string(
            index=False
        )
    )


# ============================================================
# REMOVE ONLY INVALID RECORDINGS
# ============================================================

clean_df = df[
    df["duration"] > 0
].copy()


# ------------------------------------------------------------
# Remove rows whose audio files could not be read
# ------------------------------------------------------------

if read_errors:

    bad_paths = {
        item["audio_path"]
        for item in read_errors
    }

    clean_df = clean_df[
        ~clean_df["audio_path"].isin(
            bad_paths
        )
    ]


# ------------------------------------------------------------
# Remove missing files
# ------------------------------------------------------------

if missing_files:

    missing_paths = {
        item["audio_path"]
        for item in missing_files
    }

    clean_df = clean_df[
        ~clean_df["audio_path"].isin(
            missing_paths
        )
    ]


# ============================================================
# RESET INDEX
# ============================================================

clean_df = clean_df.reset_index(
    drop=True
)


# ============================================================
# SAVE CLEAN MANIFEST
# ============================================================

OUTPUT_MANIFEST.parent.mkdir(
    parents=True,
    exist_ok=True
)


clean_df.to_csv(
    OUTPUT_MANIFEST,
    index=False
)


# ============================================================
# FINAL SUMMARY
# ============================================================

print()
print("=" * 70)
print("CLEAN MANIFEST SUMMARY")
print("=" * 70)

print(
    f"Original recordings: "
    f"{len(df):,}"
)

print(
    f"Removed recordings: "
    f"{len(df) - len(clean_df):,}"
)

print(
    f"Clean recordings: "
    f"{len(clean_df):,}"
)

print(
    f"Original participants: "
    f"{df['participant_id'].nunique():,}"
)

print(
    f"Clean participants: "
    f"{clean_df['participant_id'].nunique():,}"
)


print()
print("=" * 70)
print("AUDIO TYPE DISTRIBUTION")
print("=" * 70)

print(
    clean_df[
        "audio_type"
    ].value_counts()
)


print()
print("=" * 70)
print("DURATION SUMMARY")
print("=" * 70)

print(
    clean_df[
        "duration"
    ].describe()
)


print()
print("=" * 70)
print("DURATION BY AUDIO TYPE")
print("=" * 70)

print(
    clean_df.groupby(
        "audio_type"
    )["duration"].describe()
)


print()
print("=" * 70)
print("CLEAN MANIFEST SAVED")
print("=" * 70)

print(
    OUTPUT_MANIFEST
)