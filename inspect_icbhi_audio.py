from pathlib import Path

import soundfile as sf
import pandas as pd


ROOT = Path(
    r".\results\option_b\raw\icbhi\ICBHI_final_database"
)


wav_files = sorted(
    ROOT.glob("*.wav")
)


rows = []

errors = []


print("=" * 70)
print("ICBHI AUDIO INSPECTION")
print("=" * 70)

print()
print(
    f"WAV files found: {len(wav_files):,}"
)


for wav_path in wav_files:

    try:

        info = sf.info(wav_path)

        rows.append(
            {
                "filename": wav_path.name,
                "sample_rate": info.samplerate,
                "channels": info.channels,
                "frames": info.frames,
                "duration": info.duration,
                "subtype": info.subtype,
                "format": info.format,
            }
        )

    except Exception as error:

        errors.append(
            (
                wav_path.name,
                str(error),
            )
        )


df = pd.DataFrame(rows)


print()
print("=" * 70)
print("SAMPLE RATE")
print("=" * 70)

print(
    df["sample_rate"]
    .value_counts()
    .sort_index()
)


print()
print("=" * 70)
print("CHANNEL COUNT")
print("=" * 70)

print(
    df["channels"]
    .value_counts()
    .sort_index()
)


print()
print("=" * 70)
print("AUDIO SUBTYPE")
print("=" * 70)

print(
    df["subtype"]
    .value_counts()
)


print()
print("=" * 70)
print("AUDIO FORMAT")
print("=" * 70)

print(
    df["format"]
    .value_counts()
)


print()
print("=" * 70)
print("DURATION")
print("=" * 70)

print(
    df["duration"].describe()
)


print()
print("=" * 70)
print("READ ERRORS")
print("=" * 70)

print(
    f"Errors: {len(errors):,}"
)


if errors:

    for filename, error in errors[:20]:

        print(
            f"{filename}: {error}"
        )


print()
print("=" * 70)
print("FIRST 10 RECORDINGS")
print("=" * 70)

print(
    df.head(10).to_string(
        index=False
    )
)