from pathlib import Path
import subprocess

import pandas as pd
import numpy as np
import librosa


# ============================================================
# PATHS
# ============================================================

INVENTORY = Path(
    r".\results\stage3_recovery_inventory.csv"
)

WAV_OUTPUT = Path(
    r".\prepared_wav"
)

MEL_OUTPUT = Path(
    r".\results\mels"
)


# ============================================================
# AUDIO SETTINGS
# ============================================================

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


# ============================================================
# LOAD INVENTORY
# ============================================================

print("=" * 70)
print("GENERATING MISSING MEL SPECTROGRAMS")
print("=" * 70)

print()
print("Loading recovery inventory...")

df = pd.read_csv(
    INVENTORY
)


# ============================================================
# ONLY PROCESS RECORDINGS THAT ARE READY
# ============================================================

df = df[
    df["status"] == "ready"
].copy()


print(
    f"Missing Mel files to generate: "
    f"{len(df):,}"
)


# ============================================================
# CONVERT AUDIO
# ============================================================

converted = 0
already_exists = 0
conversion_failed = 0
mel_failed = 0


for counter, (_, row) in enumerate(
    df.iterrows(),
    start=1
):

    uuid = str(
        row["uuid"]
    )

    source = Path(
        row["source"]
    )


    mel_path = (
        MEL_OUTPUT
        / f"{uuid}_melspec.npy"
    )

    wav_path = (
        WAV_OUTPUT
        / f"{uuid}.wav"
    )


    # --------------------------------------------------------
    # Safety check
    # --------------------------------------------------------

    if mel_path.exists():

        already_exists += 1

        print(
            f"[EXISTS] {uuid}"
        )

        continue


    print(
        f"[{counter:,}/{len(df):,}] "
        f"[CONVERT] {uuid} | "
        f"{source.suffix}"
    )


    # --------------------------------------------------------
    # Convert to WAV with FFmpeg
    # --------------------------------------------------------

    command = [
        "ffmpeg",

        "-hide_banner",

        "-loglevel",
        "error",

        "-y",

        "-i",
        str(source),

        "-vn",

        "-ar",
        str(TARGET_SR),

        "-ac",
        "1",

        "-c:a",
        "pcm_s16le",

        str(wav_path),
    ]


    result = subprocess.run(
        command,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )


    if result.returncode != 0:

        conversion_failed += 1

        print(
            f"[FAIL CONVERT] {uuid}"
        )

        print(
            result.stderr.strip()
        )

        continue


    # --------------------------------------------------------
    # Load WAV
    # --------------------------------------------------------

    try:

        waveform, sr = librosa.load(
            str(wav_path),
            sr=TARGET_SR,
            mono=True,
        )


    except Exception as error:

        mel_failed += 1

        print(
            f"[FAIL LOAD] {uuid}: "
            f"{error}"
        )

        continue


    # --------------------------------------------------------
    # Generate Mel spectrogram
    # --------------------------------------------------------

    try:

        mel = librosa.feature.melspectrogram(
            y=waveform,
            sr=sr,
            n_fft=N_FFT,
            hop_length=HOP_LENGTH,
            n_mels=N_MELS,
        )


        log_mel = librosa.power_to_db(
            mel,
            ref=np.max,
        )


        np.save(
            mel_path,
            log_mel,
        )


        converted += 1

        print(
            f"[OK] {uuid} "
            f"-> {log_mel.shape}"
        )


    except Exception as error:

        mel_failed += 1

        print(
            f"[FAIL MEL] {uuid}: "
            f"{error}"
        )


    # --------------------------------------------------------
    # Progress summary
    # --------------------------------------------------------

    if counter % 25 == 0:

        print()
        print(
            f"Progress: "
            f"{counter:,}/{len(df):,}"
        )

        print(
            f"Generated: {converted:,}"
        )

        print(
            f"Conversion failures: "
            f"{conversion_failed:,}"
        )

        print(
            f"Mel failures: "
            f"{mel_failed:,}"
        )

        print()


# ============================================================
# FINAL SUMMARY
# ============================================================

print()
print("=" * 70)
print("MEL RECOVERY COMPLETE")
print("=" * 70)

print()

print(
    f"Already existed:       "
    f"{already_exists:,}"
)

print(
    f"Successfully generated: "
    f"{converted:,}"
)

print(
    f"Conversion failures:   "
    f"{conversion_failed:,}"
)

print(
    f"Mel generation errors: "
    f"{mel_failed:,}"
)

print()

print(
    f"Mel directory:"
)

print(
    MEL_OUTPUT
)