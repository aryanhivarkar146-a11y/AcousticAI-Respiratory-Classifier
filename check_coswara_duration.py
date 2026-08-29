from pathlib import Path

import pandas as pd
import soundfile as sf


MANIFEST = Path(
    r".\results\option_b\manifests"
    r"\coswara_cough_manifest.csv"
)


print("=" * 70)
print("COSWARA DURATION QUALITY CHECK")
print("=" * 70)


df = pd.read_csv(
    MANIFEST
)


results = []


for _, row in df.iterrows():

    path = Path(
        row["audio_path"]
    )

    info = sf.info(path)

    results.append(
        {
            "participant_id":
                row["participant_id"],

            "audio_type":
                row["audio_type"],

            "path":
                str(path),

            "sample_rate":
                info.samplerate,

            "frames":
                info.frames,

            "duration":
                info.duration,
        }
    )


audio_df = pd.DataFrame(
    results
)


# ------------------------------------------------------------
# Exact zero duration
# ------------------------------------------------------------

zero = audio_df[
    audio_df["duration"] <= 0
]


# ------------------------------------------------------------
# Very short recordings
# ------------------------------------------------------------

short_05 = audio_df[
    audio_df["duration"] < 0.5
]


short_1 = audio_df[
    audio_df["duration"] < 1.0
]


print()
print("=" * 70)
print("EXACT ZERO-DURATION RECORDINGS")
print("=" * 70)

print(
    f"Count: {len(zero)}"
)


if len(zero) > 0:

    print(
        zero.to_string(
            index=False
        )
    )


print()
print("=" * 70)
print("RECORDINGS SHORTER THAN 0.5 SECONDS")
print("=" * 70)

print(
    f"Count: {len(short_05)}"
)


if len(short_05) > 0:

    print(
        short_05.to_string(
            index=False
        )
    )


print()
print("=" * 70)
print("RECORDINGS SHORTER THAN 1 SECOND")
print("=" * 70)

print(
    f"Count: {len(short_1)}"
)


if len(short_1) > 0:

    print(
        short_1.to_string(
            index=False
        )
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
print("SAMPLE RATE + DURATION")
print("=" * 70)

print(
    audio_df.groupby(
        "sample_rate"
    )["duration"].agg(
        [
            "count",
            "min",
            "median",
            "max",
        ]
    )
)


print()
print("=" * 70)
print("CHECK COMPLETE")
print("=" * 70)