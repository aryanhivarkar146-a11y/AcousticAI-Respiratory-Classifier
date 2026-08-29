from pathlib import Path

import librosa
import numpy as np
import pandas as pd
from tqdm import tqdm


# ============================================================
# PATHS
# ============================================================

INPUT_MANIFEST = Path(
    r".\results\option_b\manifests"
    r"\coswara_cough_manifest_split.csv"
)

OUTPUT_MANIFEST = Path(
    r".\results\option_b\manifests"
    r"\coswara_mel_manifest.csv"
)

MEL_DIR = Path(
    r".\results\option_b\mels\coswara"
)


# ============================================================
# AUDIO / MEL CONFIGURATION
# ============================================================

TARGET_SR = 16000

N_MELS = 128

N_FFT = 2048

HOP_LENGTH = 512

FMIN = 20

FMAX = 8000

TARGET_FRAMES = 188


# ============================================================
# PREPARE DIRECTORIES
# ============================================================

MEL_DIR.mkdir(
    parents=True,
    exist_ok=True
)

OUTPUT_MANIFEST.parent.mkdir(
    parents=True,
    exist_ok=True
)


# ============================================================
# LOAD MANIFEST
# ============================================================

print("=" * 70)
print("PREPARING COSWARA MEL SPECTROGRAMS")
print("=" * 70)


if not INPUT_MANIFEST.exists():

    raise FileNotFoundError(
        f"Input manifest not found:\n{INPUT_MANIFEST}"
    )


df = pd.read_csv(
    INPUT_MANIFEST
)


print()
print(
    f"Input recordings: {len(df):,}"
)


# ============================================================
# MEL FUNCTION
# ============================================================

def audio_to_mel(audio_path):

    # --------------------------------------------------------
    # Load + resample
    # --------------------------------------------------------

    y, sr = librosa.load(
        audio_path,
        sr=TARGET_SR,
        mono=True
    )


    # --------------------------------------------------------
    # Reject empty audio
    # --------------------------------------------------------

    if y is None or len(y) == 0:

        raise ValueError(
            "Empty audio"
        )


    # --------------------------------------------------------
    # Remove DC offset
    # --------------------------------------------------------

    y = y - np.mean(y)


    # --------------------------------------------------------
    # Peak normalization
    # --------------------------------------------------------

    peak = np.max(
        np.abs(y)
    )

    if peak > 0:

        y = y / peak


    # --------------------------------------------------------
    # Log-Mel spectrogram
    # --------------------------------------------------------

    mel = librosa.feature.melspectrogram(
        y=y,
        sr=TARGET_SR,
        n_fft=N_FFT,
        hop_length=HOP_LENGTH,
        n_mels=N_MELS,
        fmin=FMIN,
        fmax=FMAX,
        power=2.0
    )


    # --------------------------------------------------------
    # Convert power → dB
    # --------------------------------------------------------

    mel_db = librosa.power_to_db(
        mel,
        ref=np.max
    )


    mel_db = mel_db.astype(
        np.float32
    )


    # --------------------------------------------------------
    # Normalize each spectrogram
    # --------------------------------------------------------

    mean = mel_db.mean()

    std = mel_db.std()

    if std > 1e-8:

        mel_db = (
            mel_db - mean
        ) / std

    else:

        mel_db = (
            mel_db - mean
        )


    # --------------------------------------------------------
    # Force fixed temporal size
    #
    # ICBHI uses 128 × 188.
    #
    # Short recordings are padded.
    # Long recordings are cropped.
    # --------------------------------------------------------

    frames = mel_db.shape[1]


    if frames < TARGET_FRAMES:

        pad_width = (
            TARGET_FRAMES - frames
        )

        mel_db = np.pad(
            mel_db,
            (
                (0, 0),
                (0, pad_width)
            ),
            mode="constant",
            constant_values=0
        )


    elif frames > TARGET_FRAMES:

        mel_db = mel_db[
            :,
            :TARGET_FRAMES
        ]


    # --------------------------------------------------------
    # Final shape check
    # --------------------------------------------------------

    if mel_db.shape != (
        N_MELS,
        TARGET_FRAMES
    ):

        raise ValueError(
            f"Unexpected Mel shape: "
            f"{mel_db.shape}"
        )


    return mel_db.astype(
        np.float32
    )


# ============================================================
# PROCESS RECORDINGS
# ============================================================

successful = []

failed = []


print()
print(
    "Generating Mel files..."
)


for _, row in tqdm(
    df.iterrows(),
    total=len(df)
):

    audio_path = Path(
        row["audio_path"]
    )


    participant_id = str(
        row["participant_id"]
    )

    audio_type = str(
        row["audio_type"]
    )

    record_date = str(
        row["record_date"]
    )

    split = str(
        row["split"]
    )


    # --------------------------------------------------------
    # Unique output filename
    # --------------------------------------------------------

    output_name = (
        f"{record_date}_"
        f"{participant_id}_"
        f"{audio_type}.npy"
    )


    output_path = (
        MEL_DIR
        / output_name
    )


    try:

        # ----------------------------------------------------
        # Reuse existing valid Mel file
        # ----------------------------------------------------

        if output_path.exists():

            mel = np.load(
                output_path
            )

            if mel.shape != (
                N_MELS,
                TARGET_FRAMES
            ):

                raise ValueError(
                    f"Existing Mel has wrong shape: "
                    f"{mel.shape}"
                )

        else:

            mel = audio_to_mel(
                audio_path
            )

            np.save(
                output_path,
                mel
            )


        successful.append(
            {
                "dataset": "Coswara",

                "participant_id":
                    participant_id,

                "record_date":
                    record_date,

                "audio_type":
                    audio_type,

                "audio_path":
                    str(audio_path),

                "mel_path":
                    str(output_path),

                "split":
                    split,

                "mel_shape":
                    f"{mel.shape[0]},"
                    f"{mel.shape[1]}",

                "mel_dtype":
                    str(mel.dtype),

                "covid_status":
                    row.get(
                        "covid_status",
                        np.nan
                    ),

                "cough":
                    row.get(
                        "cough",
                        np.nan
                    ),

                "fever":
                    row.get(
                        "fever",
                        np.nan
                    ),

                "cold":
                    row.get(
                        "cold",
                        np.nan
                    ),

                "asthma":
                    row.get(
                        "asthma",
                        np.nan
                    ),

                "pneumonia":
                    row.get(
                        "pneumonia",
                        np.nan
                    ),

                "others_resp":
                    row.get(
                        "others_resp",
                        np.nan
                    ),

                "test_status":
                    row.get(
                        "test_status",
                        np.nan
                    ),
            }
        )


    except Exception as error:

        failed.append(
            {
                "participant_id":
                    participant_id,

                "audio_type":
                    audio_type,

                "audio_path":
                    str(audio_path),

                "error":
                    str(error),
            }
        )


# ============================================================
# SAVE MANIFEST
# ============================================================

mel_df = pd.DataFrame(
    successful
)


mel_df.to_csv(
    OUTPUT_MANIFEST,
    index=False
)


# ============================================================
# SUMMARY
# ============================================================

print()
print("=" * 70)
print("COSWARA MEL PREPARATION COMPLETE")
print("=" * 70)


print()
print(
    f"Successful: {len(successful):,}"
)

print(
    f"Failed: {len(failed):,}"
)


print()
print("=" * 70)
print("AUDIO TYPE DISTRIBUTION")
print("=" * 70)

if not mel_df.empty:

    print(
        mel_df[
            "audio_type"
        ].value_counts()
    )


print()
print("=" * 70)
print("SPLIT DISTRIBUTION")
print("=" * 70)

if not mel_df.empty:

    print(
        mel_df[
            "split"
        ].value_counts()
    )


print()
print("=" * 70)
print("MEL SHAPES")
print("=" * 70)

if not mel_df.empty:

    print(
        mel_df[
            "mel_shape"
        ].value_counts()
    )


# ============================================================
# VERIFY SAMPLE
# ============================================================

if not mel_df.empty:

    sample_path = Path(
        mel_df.iloc[0][
            "mel_path"
        ]
    )

    sample = np.load(
        sample_path
    )

    print()
    print("=" * 70)
    print("FIRST MEL FILE")
    print("=" * 70)

    print(
        f"Shape: {sample.shape}"
    )

    print(
        f"dtype: {sample.dtype}"
    )

    print(
        f"min: {sample.min()}"
    )

    print(
        f"max: {sample.max()}"
    )

    print(
        f"mean: {sample.mean()}"
    )

    print(
        f"std: {sample.std()}"
    )


# ============================================================
# FAILURES
# ============================================================

if failed:

    print()
    print("=" * 70)
    print("FIRST 20 FAILURES")
    print("=" * 70)

    for item in failed[:20]:

        print(item)


print()
print("=" * 70)
print("SAVED")
print("=" * 70)

print()
print(
    "Manifest:"
)

print(
    OUTPUT_MANIFEST
)

print()
print(
    "Mel directory:"
)

print(
    MEL_DIR
)