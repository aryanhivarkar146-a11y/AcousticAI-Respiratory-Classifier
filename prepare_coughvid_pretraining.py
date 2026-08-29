from pathlib import Path
from collections import Counter

import numpy as np
import pandas as pd
import librosa


# ============================================================
# COUGHVID PRETRAINING DATA PREPARATION
# ============================================================

ROOT = Path(
    r"C:\Offline Edge-AI Acoustic model\coughvid_20211012"
)

METADATA_PATH = (
    ROOT /
    "metadata_compiled.csv"
)

OUTPUT_ROOT = Path(
    r"C:\Offline Edge-AI Acoustic model"
    r"\results\coughvid_pretraining"
)

MEL_DIR = (
    OUTPUT_ROOT /
    "mels"
)

MANIFEST_DIR = (
    OUTPUT_ROOT /
    "manifests"
)

MANIFEST_PATH = (
    MANIFEST_DIR /
    "coughvid_pretraining_manifest.csv"
)

FAILED_PATH = (
    MANIFEST_DIR /
    "coughvid_pretraining_failures.csv"
)


# ============================================================
# AUDIO
# ============================================================

AUDIO_EXTENSIONS = {
    ".wav",
    ".webm",
    ".ogg",
}

TARGET_SAMPLE_RATE = 22050

N_MELS = 128

N_FFT = 2048

HOP_LENGTH = 512

TARGET_FRAMES = 188


# ============================================================
# LABEL COLUMNS
# ============================================================

COUGH_TYPE_COLUMNS = [
    "cough_type_1",
    "cough_type_2",
    "cough_type_3",
    "cough_type_4",
]


LABEL_MAP = {
    "dry": 0,
    "wet": 1,
}


# ============================================================
# HELPERS
# ============================================================

def clean_label(value):

    if pd.isna(value):
        return None

    value = str(value).strip().lower()

    if value == "":
        return None

    return value


def get_consensus(row):

    labels = []

    for column in COUGH_TYPE_COLUMNS:

        value = clean_label(
            row[column]
        )

        if value is None:
            continue

        if value not in {
            "dry",
            "wet",
            "unknown",
        }:
            continue

        # Unknown is not a usable supervised label.
        if value == "unknown":
            continue

        labels.append(value)

    if not labels:
        return None

    counts = Counter(labels)

    most_common = counts.most_common()

    # --------------------------------------------------------
    # Single annotation
    # --------------------------------------------------------

    if len(labels) == 1:

        return labels[0]

    # --------------------------------------------------------
    # Majority consensus
    # --------------------------------------------------------

    best_label = (
        most_common[0][0]
    )

    best_count = (
        most_common[0][1]
    )

    second_count = (
        most_common[1][1]
        if len(most_common) > 1
        else 0
    )

    # Exclude ties.
    if best_count == second_count:
        return None

    # Require at least 50% agreement.
    if (
        best_count / len(labels)
        < 0.50
    ):
        return None

    return best_label


def find_audio_file(uuid):

    # UUID filename is known from the audit.
    for extension in AUDIO_EXTENSIONS:

        path = (
            ROOT /
            f"{uuid}{extension}"
        )

        if path.exists():
            return path

    return None


def fix_time_dimension(
    mel,
    target_frames=TARGET_FRAMES,
):

    current_frames = mel.shape[1]

    # --------------------------------------------------------
    # Too short -> right pad
    # --------------------------------------------------------

    if current_frames < target_frames:

        pad_width = (
            target_frames
            -
            current_frames
        )

        if current_frames > 0:

            pad_value = float(
                mel[:, -1].mean()
            )

        else:

            pad_value = 0.0

        mel = np.pad(
            mel,
            (
                (0, 0),
                (0, pad_width),
            ),
            mode="constant",
            constant_values=pad_value,
        )

    # --------------------------------------------------------
    # Too long -> center crop
    # --------------------------------------------------------

    elif current_frames > target_frames:

        start = (
            current_frames
            -
            target_frames
        ) // 2

        mel = mel[
            :,
            start:
            start + target_frames
        ]

    return mel


def compute_mel(
    audio_path,
):

    waveform, sample_rate = (
        librosa.load(
            str(audio_path),
            sr=TARGET_SAMPLE_RATE,
            mono=True,
        )
    )

    if waveform.size == 0:
        raise ValueError(
            "Empty audio"
        )

    # --------------------------------------------------------
    # Log-Mel
    # --------------------------------------------------------

    mel = (
        librosa.feature.melspectrogram(
            y=waveform,
            sr=sample_rate,
            n_fft=N_FFT,
            hop_length=HOP_LENGTH,
            n_mels=N_MELS,
        )
    )

    mel = librosa.power_to_db(
        mel,
        ref=np.max,
    )

    mel = mel.astype(
        np.float32
    )

    mel = fix_time_dimension(
        mel
    )

    # --------------------------------------------------------
    # Final safety
    # --------------------------------------------------------

    if mel.shape != (
        N_MELS,
        TARGET_FRAMES,
    ):

        raise ValueError(
            f"Unexpected Mel shape: "
            f"{mel.shape}"
        )

    if not np.isfinite(
        mel
    ).all():

        raise ValueError(
            "Mel contains NaN/Inf"
        )

    return mel


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 70)
    print(
        "COUGHVID PRETRAINING PREPARATION"
    )
    print("=" * 70)

    # --------------------------------------------------------
    # Directories
    # --------------------------------------------------------

    MEL_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    MANIFEST_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    # --------------------------------------------------------
    # Metadata
    # --------------------------------------------------------

    if not METADATA_PATH.exists():

        raise FileNotFoundError(
            f"Metadata not found:\n"
            f"{METADATA_PATH}"
        )

    print()
    print(
        "Loading metadata..."
    )

    df = pd.read_csv(
        METADATA_PATH
    )

    print(
        f"Metadata rows: "
        f"{len(df):,}"
    )

    # --------------------------------------------------------
    # Build labels
    # --------------------------------------------------------

    print()
    print(
        "Resolving cough-type labels..."
    )

    df["cough_label"] = (
        df.apply(
            get_consensus,
            axis=1,
        )
    )

    usable = df[
        df["cough_label"].isin(
            LABEL_MAP.keys()
        )
    ].copy()

    print()
    print(
        f"Usable labeled records: "
        f"{len(usable):,}"
    )

    print()
    print(
        "Label distribution:"
    )

    print(
        usable[
            "cough_label"
        ]
        .value_counts()
        .to_string()
    )

    # --------------------------------------------------------
    # Audio matching
    # --------------------------------------------------------

    print()
    print(
        "Matching audio..."
    )

    usable["audio_path"] = (
        usable["uuid"]
        .apply(
            find_audio_file
        )
    )

    usable["audio_exists"] = (
        usable["audio_path"]
        .notna()
    )

    print(
        f"Audio found: "
        f"{usable['audio_exists'].sum():,}"
    )

    print(
        f"Audio missing: "
        f"{(~usable['audio_exists']).sum():,}"
    )

    usable = usable[
        usable["audio_exists"]
    ].copy()

    # --------------------------------------------------------
    # Generate Mels
    # --------------------------------------------------------

    print()
    print(
        "Generating CougVID Mel files..."
    )

    successful = []

    failures = []

    total = len(usable)

    for number, (_, row) in enumerate(
        usable.iterrows(),
        start=1,
    ):

        uuid = str(
            row["uuid"]
        )

        audio_path = Path(
            row["audio_path"]
        )

        output_path = (
            MEL_DIR /
            f"{uuid}.npy"
        )

        try:

            if output_path.exists():

                mel = np.load(
                    output_path
                )

                if mel.shape != (
                    N_MELS,
                    TARGET_FRAMES,
                ):

                    raise ValueError(
                        f"Existing Mel has "
                        f"wrong shape: "
                        f"{mel.shape}"
                    )

            else:

                mel = compute_mel(
                    audio_path
                )

                np.save(
                    output_path,
                    mel
                )

            successful.append(
                {
                    "uuid":
                        uuid,

                    "audio_path":
                        str(audio_path),

                    "mel_path":
                        str(output_path),

                    "cough_label":
                        row[
                            "cough_label"
                        ],

                    "label":
                        LABEL_MAP[
                            row[
                                "cough_label"
                            ]
                        ],

                    "status":
                        row.get(
                            "status",
                            None
                        ),

                    "age":
                        row.get(
                            "age",
                            None
                        ),

                    "gender":
                        row.get(
                            "gender",
                            None
                        ),
                }
            )

            if (
                number % 50 == 0
                or
                number == total
            ):

                print(
                    f"[{number:,}/{total:,}] "
                    f"processed"
                )

        except Exception as error:

            failures.append(
                {
                    "uuid":
                        uuid,

                    "audio_path":
                        str(audio_path),

                    "error":
                        str(error),
                }
            )

            print(
                f"[FAIL] {uuid}: "
                f"{error}"
            )

    # --------------------------------------------------------
    # Save manifest
    # --------------------------------------------------------

    manifest_df = pd.DataFrame(
        successful
    )

    if len(manifest_df) == 0:

        raise RuntimeError(
            "No CougVID recordings "
            "were successfully processed."
        )

    manifest_df.to_csv(
        MANIFEST_PATH,
        index=False,
    )

    failure_df = pd.DataFrame(
        failures
    )

    failure_df.to_csv(
        FAILED_PATH,
        index=False,
    )

    # --------------------------------------------------------
    # Summary
    # --------------------------------------------------------

    print()
    print("=" * 70)
    print(
        "COUGHVID PRETRAINING COMPLETE"
    )
    print("=" * 70)

    print()
    print(
        f"Successful: "
        f"{len(manifest_df):,}"
    )

    print(
        f"Failed: "
        f"{len(failure_df):,}"
    )

    print()
    print(
        "Label distribution:"
    )

    print(
        manifest_df[
            "cough_label"
        ]
        .value_counts()
        .to_string()
    )

    print()
    print(
        "Mel shape:"
    )

    shapes = []

    for path in manifest_df[
        "mel_path"
    ].head(100):

        array = np.load(
            path
        )

        shapes.append(
            tuple(array.shape)
        )

    print(
        Counter(shapes)
    )

    print()
    print(
        "Manifest:"
    )

    print(
        MANIFEST_PATH
    )

    print()
    print(
        "Failures:"
    )

    print(
        FAILED_PATH
    )

    print()
    print(
        "Mel directory:"
    )

    print(
        MEL_DIR
    )

    print()
    print("=" * 70)


if __name__ == "__main__":
    main()