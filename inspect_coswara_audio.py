from pathlib import Path

import soundfile as sf
import pandas as pd


MANIFEST = Path(
    r".\results\option_b\manifests"
    r"\coswara_cough_manifest.csv"
)


print("=" * 70)
print("COSWARA COUGH AUDIO INSPECTION")
print("=" * 70)


df = pd.read_csv(
    MANIFEST
)


print()
print(
    f"Manifest rows: {len(df):,}"
)

print(
    f"Unique participants: "
    f"{df['participant_id'].nunique():,}"
)


rows = []

errors = []


for _, row in df.iterrows():

    path = Path(
        row["audio_path"]
    )

    try:

        info = sf.info(
            path
        )

        rows.append(
            {
                "participant_id":
                    row["participant_id"],

                "audio_type":
                    row["audio_type"],

                "sample_rate":
                    info.samplerate,

                "channels":
                    info.channels,

                "frames":
                    info.frames,

                "duration":
                    info.duration,

                "subtype":
                    info.subtype,

                "format":
                    info.format,
            }
        )

    except Exception as error:

        errors.append(
            (
                str(path),
                str(error),
            )
        )


audio_df = pd.DataFrame(
    rows
)


print()
print("=" * 70)
print("SAMPLE RATE")
print("=" * 70)

print(
    audio_df[
        "sample_rate"
    ]
    .value_counts()
    .sort_index()
)


print()
print("=" * 70)
print("CHANNELS")
print("=" * 70)

print(
    audio_df[
        "channels"
    ]
    .value_counts()
    .sort_index()
)


print()
print("=" * 70)
print("SUBTYPE")
print("=" * 70)

print(
    audio_df[
        "subtype"
    ]
    .value_counts()
)


print()
print("=" * 70)
print("FORMAT")
print("=" * 70)

print(
    audio_df[
        "format"
    ]
    .value_counts()
)


print()
print("=" * 70)
print("DURATION")
print("=" * 70)

print(
    audio_df[
        "duration"
    ].describe()
)


print()
print("=" * 70)
print("DURATION BY AUDIO TYPE")
print("=" * 70)

print(
    audio_df.groupby(
        "audio_type"
    )["duration"].describe()
)


print()
print("=" * 70)
print("READ ERRORS")
print("=" * 70)

print(
    f"Errors: {len(errors):,}"
)


if errors:

    for item in errors[:20]:

        print(item)


print()
print("=" * 70)
print("FIRST 10 RECORDINGS")
print("=" * 70)

print(
    audio_df.head(
        10
    ).to_string(
        index=False
    )
)