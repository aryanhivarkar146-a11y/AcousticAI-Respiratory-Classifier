from pathlib import Path
import pandas as pd


ROOT = Path(
    r".\results\option_b\raw\icbhi\ICBHI_final_database"
)

OUTPUT_DIR = Path(
    r".\results\option_b\manifests"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

OUTPUT_FILE = (
    OUTPUT_DIR / "icbhi_cycle_manifest.csv"
)


SKIP_FILES = {
    "filename_differences.txt",
    "filename_format.txt",
    "ICBHI_Challenge_demographic_information.txt",
    "ICBHI_Challenge_diagnosis.txt",
    "ICBHI_challenge_train_test.txt",
}


def get_acoustic_class(crackle, wheeze):

    if crackle == 0 and wheeze == 0:
        return "normal"

    if crackle == 0 and wheeze == 1:
        return "wheeze"

    if crackle == 1 and wheeze == 0:
        return "crackle"

    if crackle == 1 and wheeze == 1:
        return "wheeze_crackle"

    raise ValueError(
        f"Invalid labels: {crackle}, {wheeze}"
    )


def parse_recording_id(recording_id):

    parts = recording_id.split("_")

    if len(parts) != 5:
        raise ValueError(
            f"Unexpected recording ID: {recording_id}"
        )

    return {
        "patient_id": parts[0],
        "recording_index": parts[1],
        "chest_location": parts[2],
        "acquisition_mode": parts[3],
        "equipment_code": parts[4],
    }


rows = []

annotation_files = 0
total_cycles = 0
bad_lines = 0


for txt_path in sorted(ROOT.glob("*.txt")):

    if txt_path.name in SKIP_FILES:
        continue

    recording_id = txt_path.stem

    wav_path = ROOT / f"{recording_id}.wav"

    if not wav_path.exists():
        print(
            f"WARNING: WAV missing: {recording_id}"
        )
        continue

    try:
        info = parse_recording_id(recording_id)

    except ValueError as error:
        print(f"WARNING: {error}")
        continue

    annotation_files += 1

    with txt_path.open(
        "r",
        encoding="utf-8",
        errors="replace"
    ) as file:

        for line_number, line in enumerate(
            file,
            start=1
        ):

            line = line.strip()

            if not line:
                continue

            parts = line.split()

            if len(parts) != 4:
                bad_lines += 1
                continue

            start_time = float(parts[0])
            end_time = float(parts[1])
            crackle = int(parts[2])
            wheeze = int(parts[3])

            acoustic_class = get_acoustic_class(
                crackle,
                wheeze
            )

            rows.append(
                {
                    "dataset": "ICBHI",
                    "patient_id": info["patient_id"],
                    "recording_id": recording_id,
                    "recording_index": info["recording_index"],
                    "audio_path": str(wav_path),
                    "start_time": start_time,
                    "end_time": end_time,
                    "duration": end_time - start_time,
                    "crackle": crackle,
                    "wheeze": wheeze,
                    "acoustic_class": acoustic_class,
                    "chest_location": info["chest_location"],
                    "acquisition_mode": info["acquisition_mode"],
                    "equipment_code": info["equipment_code"],
                }
            )

            total_cycles += 1


manifest = pd.DataFrame(rows)


manifest.to_csv(
    OUTPUT_FILE,
    index=False
)


print()
print("=" * 70)
print("ICBHI MANIFEST CREATED")
print("=" * 70)

print()
print(
    f"Annotation files processed: "
    f"{annotation_files:,}"
)

print(
    f"Respiratory cycles: "
    f"{total_cycles:,}"
)

print(
    f"Invalid annotation lines: "
    f"{bad_lines:,}"
)

print()
print("ACOUSTIC CLASS DISTRIBUTION")
print("-" * 70)

print(
    manifest["acoustic_class"].value_counts()
)

print()
print(
    f"Manifest saved to:\n"
    f"{OUTPUT_FILE}"
)