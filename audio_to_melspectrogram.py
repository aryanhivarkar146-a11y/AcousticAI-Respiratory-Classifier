"""
CoughVID -> WAV -> Log-Mel Spectrogram Pipeline
================================================

Designed specifically for the CoughVID 2021-10-12 dataset.

Expected structure:

    coughvid_20211012/
    ├── metadata_compiled.csv
    ├── 00014dcc-0f06-4c27-8c7b-737b18a2c4fc.webm
    ├── 00039425-7f3e-42aa-ac13-834aaa2b6b92.webm
    ├── ...
    └── *.ogg

metadata_compiled.csv contains:
    uuid
    cough_detected
    ...

Pipeline:

    metadata_compiled.csv
            |
            v
    cough_detected >= threshold
            |
            v
          uuid
            |
            v
    find UUID.webm / UUID.ogg
            |
            v
    FFmpeg -> 48 kHz PCM WAV
            |
            v
       prepared_wav/
            |
            v
       Log-Mel Spectrogram
            |
            +--> *_melspec.npy
            +--> *_melspec.png
            +--> *_before_after.png

Requirements:

    pip install numpy librosa soundfile matplotlib noisereduce

    FFmpeg must be installed and available on PATH.
"""

import argparse
import csv
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import librosa
import librosa.display
import soundfile as sf
import noisereduce as nr

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt


# ============================================================================
# CoughVID DATASET
# ============================================================================

SOURCE_EXTENSIONS = [".webm", ".ogg"]


def check_ffmpeg():
    """Check that FFmpeg is available."""

    if shutil.which("ffmpeg") is None:
        raise RuntimeError(
            "FFmpeg was not found on PATH.\n\n"
            "Run this in PowerShell:\n"
            "    ffmpeg -version\n\n"
            "If that does not work, FFmpeg needs to be added to PATH."
        )


def find_source_audio(
    uuid: str,
    audio_root: Path,
):
    """
    Find the audio recording corresponding to a CoughVID UUID.

    CoughVID recordings use the UUID as the filename and can be
    WebM or OGG.
    """

    uuid = uuid.strip()

    for extension in SOURCE_EXTENSIONS:

        candidate = audio_root / f"{uuid}{extension}"

        if candidate.exists():
            return candidate

    return None


def convert_to_wav(
    source_path: Path,
    destination_path: Path,
):
    """
    Convert WebM/OGG Opus -> 48 kHz PCM WAV.

    Output:
        48,000 Hz
        signed 16-bit PCM
    """

    destination_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    temporary_path = destination_path.with_name(
    destination_path.stem + ".tmp.wav"
)

    command = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-i",
        str(source_path),
        "-vn",
        "-ar",
        "48000",
        "-c:a",
        "pcm_s16le",
        str(temporary_path),
    ]

    result = subprocess.run(
        command,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )

    if result.returncode != 0:

        if temporary_path.exists():
            temporary_path.unlink()

        error = result.stderr.strip()

        raise RuntimeError(
            error or "FFmpeg conversion failed."
        )

    temporary_path.replace(
        destination_path
    )


def prepare_coughvid_audio(
    metadata_path: Path,
    audio_root: Path,
    wav_output: Path,
    threshold: float,
    overwrite: bool = False,
):
    """
    Filter metadata_compiled.csv using cough_detected and convert
    qualifying CoughVID recordings to 48 kHz WAV.
    """

    wav_output.mkdir(
        parents=True,
        exist_ok=True,
    )

    check_ffmpeg()

    if not metadata_path.exists():

        raise FileNotFoundError(
            f"Metadata file not found:\n{metadata_path}"
        )

    if not audio_root.exists():

        raise FileNotFoundError(
            f"Audio directory not found:\n{audio_root}"
        )

    print()
    print("=" * 70)
    print("CoughVID DATASET PREPARATION")
    print("=" * 70)
    print(f"Metadata:       {metadata_path}")
    print(f"Audio root:     {audio_root}")
    print(f"WAV output:     {wav_output}")
    print(f"Threshold:      {threshold}")
    print()

    prepared_files = []
    filtered_rows = []

    total_rows = 0
    selected = 0
    below_threshold = 0
    missing_audio = 0
    already_exists = 0
    conversion_failed = 0
    invalid_confidence = 0

    with metadata_path.open(
        "r",
        encoding="utf-8-sig",
        newline="",
    ) as f:

        reader = csv.DictReader(f)

        if not reader.fieldnames:

            raise ValueError(
                "metadata_compiled.csv has no header."
            )

        required_columns = [
            "uuid",
            "cough_detected",
        ]

        for column in required_columns:

            if column not in reader.fieldnames:

                raise ValueError(
                    f"Required column '{column}' "
                    f"was not found in metadata_compiled.csv.\n\n"
                    f"Available columns:\n"
                    f"{', '.join(reader.fieldnames)}"
                )

        print(
            "CSV columns verified: uuid + cough_detected"
        )
        print()

        for row_number, row in enumerate(
            reader,
            start=2,
        ):

            total_rows += 1

            # --------------------------------------------------------------
            # UUID
            # --------------------------------------------------------------

            uuid = str(
                row.get("uuid", "")
            ).strip()

            if not uuid:

                print(
                    f"[WARN] Row {row_number}: "
                    f"missing UUID.",
                    file=sys.stderr,
                )

                continue

            # --------------------------------------------------------------
            # cough_detected confidence
            # --------------------------------------------------------------

            raw_confidence = row.get(
                "cough_detected",
                "",
            )

            try:

                confidence = float(
                    raw_confidence
                )

            except (TypeError, ValueError):

                invalid_confidence += 1

                print(
                    f"[WARN] Row {row_number}: "
                    f"invalid cough_detected="
                    f"'{raw_confidence}'.",
                    file=sys.stderr,
                )

                continue

            # --------------------------------------------------------------
            # FILTER
            # --------------------------------------------------------------

            if confidence < threshold:

                below_threshold += 1

                continue

            selected += 1

            # --------------------------------------------------------------
            # FIND AUDIO
            # --------------------------------------------------------------

            source_path = find_source_audio(
                uuid,
                audio_root,
            )

            if source_path is None:

                missing_audio += 1

                print(
                    f"[MISSING] {uuid} "
                    f"(cough_detected={confidence:.4f})",
                    file=sys.stderr,
                )

                continue

            # --------------------------------------------------------------
            # OUTPUT WAV
            # --------------------------------------------------------------

            destination_path = (
                wav_output / f"{uuid}.wav"
            )

            if (
                destination_path.exists()
                and not overwrite
            ):

                already_exists += 1

                prepared_files.append(
                    destination_path
                )

                filtered_rows.append(row)

                continue

            print(
                f"[CONVERT] {uuid} "
                f"| {source_path.suffix} "
                f"| cough_detected={confidence:.4f}"
            )

            try:

                convert_to_wav(
                    source_path,
                    destination_path,
                )

                prepared_files.append(
                    destination_path
                )

                filtered_rows.append(row)

            except Exception as exc:

                conversion_failed += 1

                print(
                    f"[FAIL] {uuid}: {exc}",
                    file=sys.stderr,
                )

    # =========================================================================
    # Save filtered metadata
    # =========================================================================

    if filtered_rows:

        metadata_output = (
            wav_output / "metadata_filtered.csv"
        )

        with metadata_output.open(
            "w",
            encoding="utf-8",
            newline="",
        ) as f:

            writer = csv.DictWriter(
                f,
                fieldnames=filtered_rows[0].keys(),
            )

            writer.writeheader()

            writer.writerows(
                filtered_rows
            )

        print()
        print(
            f"Filtered metadata saved:\n"
            f"{metadata_output}"
        )

    # =========================================================================
    # SUMMARY
    # =========================================================================

    print()
    print("-" * 70)
    print("DATASET PREPARATION SUMMARY")
    print("-" * 70)

    print(
        f"Total CSV rows:       {total_rows:,}"
    )

    print(
        f"Above threshold:      {selected:,}"
    )

    print(
        f"Below threshold:      {below_threshold:,}"
    )

    print(
        f"Prepared WAV files:   {len(prepared_files):,}"
    )

    print(
        f"Already existed:      {already_exists:,}"
    )

    print(
        f"Missing audio:        {missing_audio:,}"
    )

    print(
        f"Invalid confidence:   {invalid_confidence:,}"
    )

    print(
        f"Conversion failures:  {conversion_failed:,}"
    )

    print()

    return prepared_files


# ============================================================================
# AUDIO LOADING
# ============================================================================

def load_audio(
    file_path: str,
    sr: int = 22050,
):
    """
    Load audio as mono.

    The prepared WAV is 48 kHz, but librosa resamples it to `sr`
    for the Log-Mel pipeline.
    """

    waveform, sample_rate = librosa.load(
        file_path,
        sr=sr,
        mono=True,
    )

    return waveform, sample_rate


# ============================================================================
# DENOISING
# ============================================================================

def spectral_gate_denoise(
    waveform: np.ndarray,
    sr: int,
    noise_clip_duration: float = None,
    stationary: bool = True,
    prop_decrease: float = 1.0,
):
    """
    Apply spectral-gating noise reduction.
    """

    noise_clip = None

    if noise_clip_duration is not None:

        n_samples = int(
            noise_clip_duration * sr
        )

        noise_clip = waveform[:n_samples]

    denoised = nr.reduce_noise(
        y=waveform,
        sr=sr,
        y_noise=noise_clip,
        stationary=stationary,
        prop_decrease=prop_decrease,
    )

    return denoised


# ============================================================================
# LOG-MEL
# ============================================================================

def compute_log_mel_spectrogram(
    waveform: np.ndarray,
    sr: int,
    n_mels: int = 128,
    n_fft: int = 2048,
    hop_length: int = 512,
):
    """
    Convert waveform -> Log-Mel Spectrogram.
    """

    mel_spec = librosa.feature.melspectrogram(
        y=waveform,
        sr=sr,
        n_fft=n_fft,
        hop_length=hop_length,
        n_mels=n_mels,
    )

    log_mel_spec = librosa.power_to_db(
        mel_spec,
        ref=np.max,
    )

    return log_mel_spec


def save_spectrogram_image(
    log_mel_spec,
    sr,
    hop_length,
    output_path,
    title="",
):
    """Save Log-Mel spectrogram PNG."""

    plt.figure(
        figsize=(10, 4)
    )

    librosa.display.specshow(
        log_mel_spec,
        sr=sr,
        hop_length=hop_length,
        x_axis="time",
        y_axis="mel",
        cmap="magma",
    )

    plt.colorbar(
        format="%+2.0f dB"
    )

    plt.title(
        title or "Log-Mel Spectrogram"
    )

    plt.tight_layout()

    plt.savefig(
        output_path,
        dpi=150,
    )

    plt.close()


def save_before_after_comparison(
    before_spec,
    after_spec,
    sr,
    hop_length,
    output_path,
    title="",
):
    """Save before/after spectrogram comparison."""

    fig, axes = plt.subplots(
        1,
        2,
        figsize=(14, 4),
    )

    img1 = librosa.display.specshow(
        before_spec,
        sr=sr,
        hop_length=hop_length,
        x_axis="time",
        y_axis="mel",
        cmap="magma",
        ax=axes[0],
    )

    axes[0].set_title(
        f"{title} — before"
    )

    fig.colorbar(
        img1,
        ax=axes[0],
        format="%+2.0f dB",
    )

    img2 = librosa.display.specshow(
        after_spec,
        sr=sr,
        hop_length=hop_length,
        x_axis="time",
        y_axis="mel",
        cmap="magma",
        ax=axes[1],
    )

    axes[1].set_title(
        f"{title} — after denoising"
    )

    fig.colorbar(
        img2,
        ax=axes[1],
        format="%+2.0f dB",
    )

    plt.tight_layout()

    plt.savefig(
        output_path,
        dpi=150,
    )

    plt.close()


# ============================================================================
# PROCESS ONE WAV
# ============================================================================

def process_file(
    input_path,
    output_dir,
    sr=22050,
    n_mels=128,
    n_fft=2048,
    hop_length=512,
    save_npy=True,
    save_png=True,
    denoise=False,
    noise_clip_duration=None,
    stationary_noise=True,
    prop_decrease=1.0,
    save_denoised_audio=False,
):
    """
    Process one WAV file.
    """

    input_path = Path(input_path)

    output_dir = Path(output_dir)

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    name = input_path.stem

    waveform, sample_rate = load_audio(
        str(input_path),
        sr=sr,
    )

    original_waveform = waveform.copy()

    # ------------------------------------------------------------------------
    # DENOISE
    # ------------------------------------------------------------------------

    if denoise:

        waveform = spectral_gate_denoise(
            waveform,
            sample_rate,
            noise_clip_duration=noise_clip_duration,
            stationary=stationary_noise,
            prop_decrease=prop_decrease,
        )

        if save_denoised_audio:

            denoised_path = (
                output_dir /
                f"{name}_denoised.wav"
            )

            sf.write(
                denoised_path,
                waveform,
                sample_rate,
            )

    # ------------------------------------------------------------------------
    # LOG-MEL
    # ------------------------------------------------------------------------

    log_mel_spec = compute_log_mel_spectrogram(
        waveform,
        sample_rate,
        n_mels=n_mels,
        n_fft=n_fft,
        hop_length=hop_length,
    )

    # ------------------------------------------------------------------------
    # NPY
    # ------------------------------------------------------------------------

    if save_npy:

        npy_path = (
            output_dir /
            f"{name}_melspec.npy"
        )

        np.save(
            npy_path,
            log_mel_spec,
        )

    # ------------------------------------------------------------------------
    # PNG
    # ------------------------------------------------------------------------

    if save_png:

        png_path = (
            output_dir /
            f"{name}_melspec.png"
        )

        save_spectrogram_image(
            log_mel_spec,
            sample_rate,
            hop_length,
            str(png_path),
            title=name,
        )

    # ------------------------------------------------------------------------
    # BEFORE / AFTER
    # ------------------------------------------------------------------------

    if denoise and save_png:

        before_spec = compute_log_mel_spectrogram(
            original_waveform,
            sample_rate,
            n_mels=n_mels,
            n_fft=n_fft,
            hop_length=hop_length,
        )

        comparison_path = (
            output_dir /
            f"{name}_before_after.png"
        )

        save_before_after_comparison(
            before_spec,
            log_mel_spec,
            sample_rate,
            hop_length,
            str(comparison_path),
            title=name,
        )

    print(
        f"[OK] {name} "
        f"-> {log_mel_spec.shape}"
    )


# ============================================================================
# PROCESS PREPARED WAV DIRECTORY
# ============================================================================

def process_wav_directory(
    wav_directory,
    output_directory,
    **kwargs,
):
    """
    Generate Log-Mel spectrograms for prepared WAV files.
    """

    wav_directory = Path(
        wav_directory
    )

    output_directory = Path(
        output_directory
    )

    wav_files = sorted(
        wav_directory.glob("*.wav")
    )

    if not wav_files:

        print(
            "No WAV files found."
        )

        return

    print()
    print("=" * 70)
    print("LOG-MEL SPECTROGRAM PROCESSING")
    print("=" * 70)

    print(
        f"WAV files found: "
        f"{len(wav_files):,}"
    )

    print()

    successful = 0
    failed = 0

    for wav_file in wav_files:

        try:

            process_file(
                str(wav_file),
                str(output_directory),
                **kwargs,
            )

            successful += 1

        except Exception as exc:

            failed += 1

            print(
                f"[FAIL] {wav_file.name}: {exc}",
                file=sys.stderr,
            )

    print()
    print("-" * 70)
    print("LOG-MEL SUMMARY")
    print("-" * 70)

    print(
        f"Successful: {successful:,}"
    )

    print(
        f"Failed:     {failed:,}"
    )


# ============================================================================
# MAIN
# ============================================================================

def main():

    parser = argparse.ArgumentParser(
        description=(
            "CoughVID confidence filtering -> "
            "48 kHz WAV conversion -> Log-Mel Spectrogram."
        )
    )

    # ------------------------------------------------------------------------
    # CoughVID paths
    # ------------------------------------------------------------------------

    parser.add_argument(
        "--metadata",
        required=True,
        help=(
            "Path to metadata_compiled.csv"
        ),
    )

    parser.add_argument(
        "--audio-root",
        required=True,
        help=(
            "Folder containing the UUID.webm / UUID.ogg recordings."
        ),
    )

    parser.add_argument(
        "--wav-output",
        required=True,
        help=(
            "Folder where filtered 48 kHz WAV files will be stored."
        ),
    )

    parser.add_argument(
        "--threshold",
        type=float,
        required=True,
        help=(
            "Minimum cough_detected confidence."
        ),
    )

    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Re-convert WAV files that already exist.",
    )

    # ------------------------------------------------------------------------
    # Log-Mel options
    # ------------------------------------------------------------------------

    parser.add_argument(
        "--output",
        required=True,
        help=(
            "Folder for Log-Mel .npy/.png files."
        ),
    )

    parser.add_argument(
        "--sr",
        type=int,
        default=22050,
        help=(
            "Sample rate used for Log-Mel calculation. "
            "Default: 22050."
        ),
    )

    parser.add_argument(
        "--n_mels",
        type=int,
        default=128,
        help="Number of Mel bands. Default: 128.",
    )

    parser.add_argument(
        "--n_fft",
        type=int,
        default=2048,
        help="FFT window size. Default: 2048.",
    )

    parser.add_argument(
        "--hop_length",
        type=int,
        default=512,
        help="Hop length. Default: 512.",
    )

    parser.add_argument(
        "--no_png",
        action="store_true",
        help="Do not generate PNG spectrograms.",
    )

    parser.add_argument(
        "--no_npy",
        action="store_true",
        help="Do not generate NPY spectrograms.",
    )

    # ------------------------------------------------------------------------
    # Denoising
    # ------------------------------------------------------------------------

    parser.add_argument(
        "--denoise",
        action="store_true",
        help="Apply spectral-gating noise reduction.",
    )

    parser.add_argument(
        "--noise_clip_duration",
        type=float,
        default=None,
        help=(
            "Seconds from the beginning of each clip "
            "to use as noise reference."
        ),
    )

    parser.add_argument(
        "--non_stationary_noise",
        action="store_true",
        help=(
            "Use non-stationary/adaptive noise reduction."
        ),
    )

    parser.add_argument(
        "--prop_decrease",
        type=float,
        default=1.0,
        help=(
            "Noise reduction strength from 0 to 1. "
            "Default: 1.0."
        ),
    )

    parser.add_argument(
        "--save_denoised_audio",
        action="store_true",
        help=(
            "Save denoised WAV files alongside spectrograms."
        ),
    )

    args = parser.parse_args()

    # ------------------------------------------------------------------------
    # Validate
    # ------------------------------------------------------------------------

    if not 0 <= args.threshold <= 1:

        parser.error(
            "--threshold must be between 0 and 1."
        )

    if not 0 <= args.prop_decrease <= 1:

        parser.error(
            "--prop_decrease must be between 0 and 1."
        )

    # ------------------------------------------------------------------------
    # STEP 1
    # ------------------------------------------------------------------------

    prepare_coughvid_audio(
        metadata_path=Path(
            args.metadata
        ),
        audio_root=Path(
            args.audio_root
        ),
        wav_output=Path(
            args.wav_output
        ),
        threshold=args.threshold,
        overwrite=args.overwrite,
    )

    # ------------------------------------------------------------------------
    # STEP 2
    # ------------------------------------------------------------------------

    process_wav_directory(
        wav_directory=Path(
            args.wav_output
        ),
        output_directory=Path(
            args.output
        ),
        sr=args.sr,
        n_mels=args.n_mels,
        n_fft=args.n_fft,
        hop_length=args.hop_length,
        save_npy=not args.no_npy,
        save_png=not args.no_png,
        denoise=args.denoise,
        noise_clip_duration=args.noise_clip_duration,
        stationary_noise=not args.non_stationary_noise,
        prop_decrease=args.prop_decrease,
        save_denoised_audio=args.save_denoised_audio,
    )


if __name__ == "__main__":
    main()