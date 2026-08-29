from pathlib import Path

import numpy as np
import pandas as pd
import librosa
from tqdm import tqdm


# ============================================================
# PATHS
# ============================================================

INPUT_MANIFEST = Path(
    r".\results\option_b\manifests"
    r"\icbhi_cycle_manifest_split.csv"
)

OUTPUT_DIR = Path(
    r".\results\option_b\mels\icbhi"
)

OUTPUT_MANIFEST = Path(
    r".\results\option_b\manifests"
    r"\icbhi_mel_manifest.csv"
)


# ============================================================
# AUDIO SETTINGS
# ============================================================

TARGET_SAMPLE_RATE = 16000

TARGET_SECONDS = 3.0

TARGET_SAMPLES = int(
    TARGET_SAMPLE_RATE
    * TARGET_SECONDS
)


# ============================================================
# MEL SETTINGS
# ============================================================

N_MELS = 128

N_FFT = 1024

HOP_LENGTH = 256


# ============================================================
# CREATE OUTPUT DIRECTORIES
# ============================================================

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# ============================================================
# LOAD MANIFEST
# ============================================================

df = pd.read_csv(
    INPUT_MANIFEST
)

print("=" * 70)
print("PREPARING ICBHI MEL SPECTROGRAMS")
print("=" * 70)

print()
print(
    f"Input cycles: "
    f"{len(df):,}"
)


# ============================================================
# AUDIO PREPARATION
# ============================================================

def prepare_audio(
    audio,
    target_samples,
):

    current_samples = len(audio)


    # --------------------------------------------------------
    # Short audio → center pad
    # --------------------------------------------------------

    if current_samples < target_samples:

        padding = (
            target_samples
            - current_samples
        )

        left = padding // 2

        right = (
            padding
            - left
        )

        audio = np.pad(
            audio,
            (left, right),
            mode="constant",
            constant_values=0.0,
        )


    # --------------------------------------------------------
    # Long audio → center crop
    # --------------------------------------------------------

    elif current_samples > target_samples:

        start = (
            current_samples
            - target_samples
        ) // 2

        audio = audio[
            start:
            start + target_samples
        ]


    return audio


# ============================================================
# MEL CONVERSION
# ============================================================

def audio_to_mel(
    audio,
    sample_rate,
):

    mel = librosa.feature.melspectrogram(
        y=audio,
        sr=sample_rate,
        n_fft=N_FFT,
        hop_length=HOP_LENGTH,
        n_mels=N_MELS,
        fmin=20,
        fmax=sample_rate // 2,
        power=2.0,
    )

    mel_db = librosa.power_to_db(
        mel,
        ref=np.max,
    )

    return mel_db.astype(
        np.float32
    )


# ============================================================
# PROCESS
# ============================================================

output_rows = []

failed = []


for index, row in tqdm(
    df.iterrows(),
    total=len(df),
    desc="Generating Mel files",
):

    try:

        audio_path = Path(
            row["audio_path"]
        )


        if not audio_path.exists():

            raise FileNotFoundError(
                f"Missing audio: "
                f"{audio_path}"
            )


        # ----------------------------------------------------
        # Load only the annotated interval
        # ----------------------------------------------------

        start_sample = int(
            round(
                float(row["start_time"])
                * TARGET_SAMPLE_RATE
            )
        )

        end_sample = int(
            round(
                float(row["end_time"])
                * TARGET_SAMPLE_RATE
            )
        )


        # Load original audio first.
        #
        # librosa handles the original sample rate and
        # resamples to 16 kHz.

        audio, _ = librosa.load(
            audio_path,
            sr=TARGET_SAMPLE_RATE,
            mono=True,
            offset=float(
                row["start_time"]
            ),
            duration=float(
                row["end_time"]
                - row["start_time"]
            ),
        )


        if len(audio) == 0:

            raise ValueError(
                "Extracted audio is empty"
            )


        # ----------------------------------------------------
        # Fixed 3-second representation
        # ----------------------------------------------------

        audio = prepare_audio(
            audio,
            TARGET_SAMPLES,
        )


        # ----------------------------------------------------
        # Mel spectrogram
        # ----------------------------------------------------

        mel = audio_to_mel(
            audio,
            TARGET_SAMPLE_RATE,
        )


        # ----------------------------------------------------
        # Per-sample normalization
        # ----------------------------------------------------

        mean = mel.mean()

        std = mel.std()

        if std > 1e-6:

            mel = (
                mel - mean
            ) / std

        else:

            mel = mel - mean


        # ----------------------------------------------------
        # Output filename
        # ----------------------------------------------------

        output_name = (
            f"{row['recording_id']}"
            f"_cycle_{index:06d}"
            f".npy"
        )

        output_path = (
            OUTPUT_DIR
            / output_name
        )


        np.save(
            output_path,
            mel,
        )


        # ----------------------------------------------------
        # Manifest row
        # ----------------------------------------------------

        output_rows.append(
            {
                "dataset": "ICBHI",

                "patient_id":
                    row["patient_id"],

                "recording_id":
                    row["recording_id"],

                "cycle_id":
                    index,

                "split":
                    row["split"],

                "start_time":
                    row["start_time"],

                "end_time":
                    row["end_time"],

                "duration":
                    row["duration"],

                "wheeze":
                    row["wheeze"],

                "crackle":
                    row["crackle"],

                "acoustic_class":
                    row[
                        "acoustic_class"
                    ],

                "chest_location":
                    row[
                        "chest_location"
                    ],

                "acquisition_mode":
                    row[
                        "acquisition_mode"
                    ],

                "equipment":
                    row[
                        "equipment_code"
                    ],

                "mel_path":
                    str(output_path),

                "mel_shape":
                    str(
                        tuple(
                            mel.shape
                        )
                    ),
            }
        )


    except Exception as error:

        failed.append(
            {
                "index": index,
                "recording_id":
                    row["recording_id"],
                "error":
                    str(error),
            }
        )


# ============================================================
# SAVE MANIFEST
# ============================================================

mel_df = pd.DataFrame(
    output_rows
)

mel_df.to_csv(
    OUTPUT_MANIFEST,
    index=False,
)


# ============================================================
# REPORT
# ============================================================

print()
print("=" * 70)
print("ICBHI MEL PREPARATION COMPLETE")
print("=" * 70)

print()
print(
    f"Successful: "
    f"{len(mel_df):,}"
)

print(
    f"Failed: "
    f"{len(failed):,}"
)


print()
print("CLASS DISTRIBUTION")
print("-" * 70)

print(
    mel_df[
        "acoustic_class"
    ]
    .value_counts()
)


print()
print("SPLIT DISTRIBUTION")
print("-" * 70)

print(
    mel_df[
        "split"
    ]
    .value_counts()
)


print()
print("MEL SHAPES")
print("-" * 70)

print(
    mel_df[
        "mel_shape"
    ]
    .value_counts()
)


if failed:

    print()
    print("=" * 70)
    print("FIRST 20 FAILURES")
    print("=" * 70)

    for item in failed[:20]:

        print(
            item
        )


print()
print(
    f"Manifest saved to:\n"
    f"{OUTPUT_MANIFEST}"
)

print()
print(
    f"Mel files saved to:\n"
    f"{OUTPUT_DIR}"
)