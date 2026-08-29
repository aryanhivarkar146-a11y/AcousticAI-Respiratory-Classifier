from pathlib import Path

ROOT = Path(
    r".\results\option_b\raw\icbhi\ICBHI_final_database"
)

bad_files = []

for txt_path in ROOT.glob("*.txt"):

    # Skip official metadata files
    if txt_path.name in {
        "ICBHI_Challenge_demographic_information.txt",
        "ICBHI_Challenge_diagnosis.txt",
        "ICBHI_challenge_train_test.txt",
    }:
        continue

    with txt_path.open(
        "r",
        encoding="utf-8",
        errors="replace",
    ) as f:

        for line_number, line in enumerate(f, start=1):

            line = line.strip()

            if not line:
                continue

            parts = line.split()

            if len(parts) != 4:

                bad_files.append(
                    (
                        txt_path.name,
                        line_number,
                        line,
                    )
                )

print("=" * 70)
print("ICBHI BAD ANNOTATION LINES")
print("=" * 70)

print()
print(
    f"Bad lines: {len(bad_files):,}"
)

for item in bad_files[:100]:

    print(
        f"{item[0]} | "
        f"line {item[1]} | "
        f"{item[2]}"
    )