"""Read-only wheeze-quality/event-localisation audit for saved V5 predictions.

The acoustic quantities are exploratory signal measures, not clinical wheeze
labels.  The blinded review files deliberately omit the TP/FN outcome so a
respiratory-acoustics reviewer can assess the original audio independently.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.io import wavfile
from scipy.signal import stft
from scipy.stats import mannwhitneyu


ROOT = Path(r"C:\Offline Edge-AI Acoustic model")
RAW = ROOT / "results" / "option_b" / "raw" / "icbhi" / "ICBHI_final_database"
DETAILS = ROOT / "results" / "option_b" / "evaluation" / "v5_wheeze_miss_analysis" / "wheeze_true_positive_and_missed_record_details.csv"
PAIRS = ROOT / "results" / "option_b" / "evaluation" / "v5_wheeze_miss_analysis" / "matched_mel_pair_selection.csv"
OUT = ROOT / "results" / "option_b" / "evaluation" / "v5_wheeze_quality_audit"
REVIEWER_PACKAGE = OUT / "reviewer_package"
BLINDED_CLIPS = REVIEWER_PACKAGE / "blinded_audio_clips"


def read_audio_segment(path, start_time, end_time):
    sample_rate, audio = wavfile.read(path)
    audio = audio.astype(np.float64)
    if audio.ndim == 2:
        audio = audio.mean(axis=1)
    scale = max(np.max(np.abs(audio)), 1.0)
    audio = audio / scale
    start = max(0, int(round(start_time * sample_rate)))
    end = min(len(audio), int(round(end_time * sample_rate)))
    return audio[start:end], sample_rate


def audio_features(audio, sample_rate):
    # Analysis band is 400–2,000 Hz: a reproducible proxy for wheeze-relevant
    # high-frequency energy, not a clinical definition of wheeze.
    if len(audio) < 128:
        return {key: np.nan for key in FEATURE_COLUMNS}
    nperseg = min(512, len(audio))
    noverlap = min(int(nperseg * 0.75), nperseg - 1)
    freqs, _, zxx = stft(audio, fs=sample_rate, nperseg=nperseg, noverlap=noverlap, boundary=None)
    power = np.abs(zxx) ** 2 + 1e-12
    total = power.sum(axis=0)
    band = (freqs >= 400) & (freqs <= min(2000, sample_rate / 2))
    high = power[band]
    high_energy = high.sum(axis=0)
    high_ratio = high_energy / total
    mean_spectrum = power[band].mean(axis=1)
    band_freqs = freqs[band]
    peak_frequency = float(band_freqs[np.argmax(mean_spectrum)]) if len(band_freqs) else np.nan
    # Spectral flatness near zero is more tonal/peaky; near one is flatter.
    flatness = float(np.exp(np.mean(np.log(high), axis=0)).mean() / np.mean(high, axis=0).mean()) if high.size else np.nan
    # Fraction of frames retaining at least half the cycle's maximum high-band
    # energy. It is an event-persistence proxy, not an event detector.
    persistence = float(np.mean(high_energy >= 0.5 * np.max(high_energy))) if len(high_energy) else np.nan
    return {
        "high_band_energy_ratio_mean": float(high_ratio.mean()),
        "high_band_energy_ratio_std": float(high_ratio.std()),
        "high_band_persistence_half_peak": persistence,
        "high_band_peak_frequency_hz": peak_frequency,
        "high_band_spectral_flatness": flatness,
        "frame_log_energy_std": float(np.log(total).std()),
        "frame_high_band_ratio_std": float(high_ratio.std()),
    }


FEATURE_COLUMNS = [
    "high_band_energy_ratio_mean", "high_band_energy_ratio_std",
    "high_band_persistence_half_peak", "high_band_peak_frequency_hz",
    "high_band_spectral_flatness", "frame_log_energy_std", "frame_high_band_ratio_std",
]


def annotation_for_cycle(record):
    path = RAW / f"{record.recording_id}.txt"
    annotations = pd.read_csv(path, sep="\t", header=None, names=["start", "end", "crackle", "wheeze"])
    matches = annotations[(annotations.start.sub(record.start_time).abs() < 1e-5) & (annotations.end.sub(record.end_time).abs() < 1e-5)]
    if len(matches) != 1:
        return {"annotation_file": str(path), "annotation_match_count": len(matches), "annotation_wheeze": np.nan, "annotation_crackle": np.nan}
    match = matches.iloc[0]
    return {"annotation_file": str(path), "annotation_match_count": 1, "annotation_wheeze": int(match.wheeze), "annotation_crackle": int(match.crackle)}


def compare_groups(records):
    rows = []
    for feature in ["duration"] + FEATURE_COLUMNS:
        tp = records.loc[records.outcome == "true_positive_wheeze", feature].dropna()
        fn = records.loc[records.outcome == "false_negative_wheeze_to_normal", feature].dropna()
        statistic, p_value = mannwhitneyu(tp, fn, alternative="two-sided")
        rows.append({
            "feature": feature, "tp_n": len(tp), "tp_mean": tp.mean(), "tp_median": tp.median(),
            "fn_n": len(fn), "fn_mean": fn.mean(), "fn_median": fn.median(),
            "fn_minus_tp_mean": fn.mean() - tp.mean(), "mann_whitney_u": statistic, "unadjusted_p_value": p_value,
        })
    return pd.DataFrame(rows)


def make_blinded_review_pack(records, pairs):
    """Create label-free clips and a form safe to give to a reviewer.

    The ICBHI .txt files must not be included: they contain the reference
    annotations and would unblind the reviewer.
    """
    BLINDED_CLIPS.mkdir(parents=True, exist_ok=True)
    indexed = records.set_index("dataset_index")
    review, key = [], []
    for pair_number, pair in pairs.reset_index(drop=True).iterrows():
        for index in [pair.tp_dataset_index, pair.fn_dataset_index]:
            record = indexed.loc[index]
            blind_id = f"pair_{pair_number + 1:02d}_{'A' if index == pair.tp_dataset_index else 'B'}"
            clip_path = BLINDED_CLIPS / f"{blind_id}.wav"
            write_blinded_clip(record, clip_path)
            review.append({
                "blind_id": blind_id, "pair_number": pair_number + 1,
                "audio_clip_file": str(clip_path),
                "clip_duration_seconds": record.duration + 0.5,
                "reviewer_wheeze_assessment": "", "reviewer_event_timing_notes": "", "reviewer_confidence_0_to_3": "", "reviewer_comments": "",
            })
            key.append({"blind_id": blind_id, "dataset_index": index, "v5_outcome": record.outcome, "predicted_label": record.predicted_label, "participant_id": record.participant_id, "recording_id": record.recording_id})
    pd.DataFrame(review).to_csv(REVIEWER_PACKAGE / "blinded_audio_review_form.csv", index=False)
    pd.DataFrame(key).to_csv(OUT / "blinded_review_key_do_not_share_with_reviewer.csv", index=False)


def write_blinded_clip(record, clip_path, context_seconds=0.25):
    """Export one review clip with short pre/post context but no label metadata."""
    sample_rate, audio = wavfile.read(RAW / f"{record.recording_id}.wav")
    if audio.ndim == 2:
        audio = audio.mean(axis=1)
    start = max(0, int(round((record.start_time - context_seconds) * sample_rate)))
    end = min(len(audio), int(round((record.end_time + context_seconds) * sample_rate)))
    clip = audio[start:end]
    if not len(clip):
        raise ValueError(f"Empty blinded review clip for {record.recording_id}")
    # Float WAV avoids clipping after a stereo recording is downmixed.
    peak = max(float(np.max(np.abs(clip))), 1.0)
    wavfile.write(clip_path, sample_rate, (clip / peak).astype(np.float32))


def write_reviewer_instructions():
    REVIEWER_PACKAGE.mkdir(parents=True, exist_ok=True)
    (REVIEWER_PACKAGE / "REVIEWER_INSTRUCTIONS.md").write_text(
        "# Blinded wheeze-audio review\n\n"
        "Review each `audio_clip_file` in the supplied CSV independently. "
        "Do not open original ICBHI recordings or annotation files; they contain "
        "reference labels and would break blinding.\n\n"
        "For each clip, enter one assessment: `clear_wheeze`, `subtle_wheeze`, "
        "`ambiguous_or_no_audible_wheeze`, or `unusable_audio`. Add brief event "
        "timing notes, a confidence score from 0 (none) to 3 (high), and optional "
        "comments. Complete all 12 rows before anyone opens the review key. Save "
        "the completed copy as `completed_blinded_audio_review_form.csv` in this "
        "folder, then run the separate unblinding script.\n",
        encoding="utf-8",
    )


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    REVIEWER_PACKAGE.mkdir(parents=True, exist_ok=True)
    records = pd.read_csv(DETAILS)
    feature_rows, annotation_rows = [], []
    for _, record in records.iterrows():
        wav_path = RAW / f"{record.recording_id}.wav"
        audio, sr = read_audio_segment(wav_path, record.start_time, record.end_time)
        feature_rows.append(audio_features(audio, sr))
        annotation_rows.append(annotation_for_cycle(record))
    records = pd.concat([records, pd.DataFrame(feature_rows), pd.DataFrame(annotation_rows)], axis=1)
    records.to_csv(OUT / "wheeze_tp_vs_fn_audio_feature_details.csv", index=False)
    comparison = compare_groups(records)
    comparison.to_csv(OUT / "wheeze_tp_vs_fn_audio_feature_comparison.csv", index=False)
    pairs = pd.read_csv(PAIRS)
    make_blinded_review_pack(records, pairs)
    write_reviewer_instructions()
    print("WHEEZE QUALITY AND EVENT-LOCALISATION AUDIT")
    print("\nFeature comparison (unadjusted exploratory tests):\n", comparison.to_string(index=False))
    print("\nAnnotation match counts:\n", records.annotation_match_count.value_counts().to_string())
    print(f"\nSaved to: {OUT}")


if __name__ == "__main__":
    main()
