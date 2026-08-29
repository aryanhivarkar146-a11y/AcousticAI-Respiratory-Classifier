import zipfile
import tarfile
import io
from pathlib import Path
from collections import Counter


# ============================================================
# COSWARA ARCHIVE INSPECTION
# ============================================================

ZIP_PATH = Path(
    r"C:\Users\aryan\Downloads\Coswara-Data-dataset-paper-publication.zip"
)


print("=" * 70)
print("COSWARA AUDIO INVENTORY")
print("=" * 70)

if not ZIP_PATH.exists():
    raise FileNotFoundError(
        f"Coswara ZIP not found:\n{ZIP_PATH}"
    )

print(f"\nArchive:")
print(ZIP_PATH)

print("\nOpening ZIP...")

zf = zipfile.ZipFile(ZIP_PATH, "r")

names = zf.namelist()

print(f"ZIP files: {len(names)}")


# ------------------------------------------------------------
# Find dated directories containing split tar archives
# ------------------------------------------------------------

tar_parts = {}

for name in names:

    lower = name.lower()

    if ".tar.gz." not in lower:
        continue

    # Example:
    #
    # 20200413/20200413.tar.gz.aa
    #
    parts = name.split("/")

    if len(parts) < 2:
        continue

    date_dir = parts[-2]
    filename = parts[-1]

    if not date_dir.isdigit():
        continue

    tar_parts.setdefault(
        date_dir,
        []
    ).append(name)


print("\nCollection dates found:")
for date in sorted(tar_parts):
    print(
        f"{date}: {len(tar_parts[date])} archive parts"
    )


# ============================================================
# STREAM MULTIPLE ZIP ENTRIES AS ONE FILE
# ============================================================

class MultiPartReader:

    def __init__(self, zip_file, part_names):

        self.zip_file = zip_file

        self.part_names = sorted(
            part_names,
            key=lambda x: x.rsplit(".", 1)[-1]
        )

        self.current_index = 0
        self.current_file = None
        self.position = 0

        self._open_next()


    def _open_next(self):

        if self.current_file is not None:

            self.current_file.close()

            self.current_file = None


        if self.current_index >= len(
            self.part_names
        ):

            return


        name = self.part_names[
            self.current_index
        ]

        self.current_file = self.zip_file.open(
            name,
            "r"
        )

        self.current_index += 1


    def read(self, size=-1):

        if size == 0:
            return b""


        chunks = []

        remaining = size


        while True:

            if self.current_file is None:
                break


            if size < 0:

                data = self.current_file.read()

            else:

                data = self.current_file.read(
                    remaining
                )


            if data:

                chunks.append(data)

                if size >= 0:

                    remaining -= len(data)

                    if remaining <= 0:
                        break

            else:

                self._open_next()

                if self.current_file is None:
                    break


        data = b"".join(chunks)

        self.position += len(data)

        return data


    def tell(self):

        return self.position


    def seekable(self):

        return False


    def close(self):

        if self.current_file is not None:

            self.current_file.close()

            self.current_file = None


# ============================================================
# INSPECT AUDIO MEMBERS
# ============================================================

audio_counter = Counter()

all_audio = []

total_audio = 0

total_tar_archives = 0


print("\n" + "=" * 70)
print("SCANNING AUDIO FILES")
print("=" * 70)


for date in sorted(tar_parts):

    parts = tar_parts[date]

    parts = sorted(
        parts,
        key=lambda x: x.rsplit(".", 1)[-1]
    )


    print(
        f"\nProcessing {date} "
        f"({len(parts)} archive parts)..."
    )


    reader = MultiPartReader(
        zf,
        parts
    )


    try:

        with tarfile.open(
            fileobj=reader,
            mode="r|gz"
        ) as tar:

            for member in tar:

                if not member.isfile():
                    continue


                name = member.name

                lower = name.lower()


                if lower.endswith(".wav"):

                    total_audio += 1

                    all_audio.append(
                        (
                            date,
                            name,
                            member.size
                        )
                    )


                    # Get filename category
                    filename = Path(
                        name
                    ).name.lower()


                    # Coswara recordings contain
                    # task names such as:
                    #
                    # cough-heavy
                    # cough-shallow
                    # breathing-deep
                    # breathing-shallow
                    # counting
                    # vowel-a
                    # vowel-e
                    # vowel-i
                    # vowel-o
                    # vowel-u

                    if "cough-heavy" in filename:

                        category = "cough-heavy"

                    elif "cough-shallow" in filename:

                        category = "cough-shallow"

                    elif "breathing-deep" in filename:

                        category = "breathing-deep"

                    elif "breathing-shallow" in filename:

                        category = "breathing-shallow"

                    elif "counting" in filename:

                        category = "counting"

                    elif "vowel" in filename:

                        category = "vowel"

                    else:

                        category = "other"


                    audio_counter[
                        category
                    ] += 1


    except Exception as e:

        print(
            f"ERROR processing {date}: {e}"
        )


    finally:

        reader.close()


# ============================================================
# SUMMARY
# ============================================================

print("\n")
print("=" * 70)
print("COSWARA AUDIO INVENTORY SUMMARY")
print("=" * 70)

print(
    f"\nTotal WAV files: {total_audio}"
)


print("\nAUDIO CATEGORY DISTRIBUTION")
print("-" * 70)

for category, count in sorted(
    audio_counter.items()
):

    print(
        f"{category:25s}: {count}"
    )


# ============================================================
# SAMPLE FILES
# ============================================================

print("\n")
print("=" * 70)
print("FIRST 50 AUDIO FILES")
print("=" * 70)

for date, name, size in all_audio[:50]:

    print(
        f"{date} | "
        f"{size:10d} bytes | "
        f"{name}"
    )


# ============================================================
# PER-DATE AUDIO COUNTS
# ============================================================

date_counter = Counter(
    date
    for date, _, _ in all_audio
)


print("\n")
print("=" * 70)
print("AUDIO FILES PER COLLECTION DATE")
print("=" * 70)

for date, count in sorted(
    date_counter.items()
):

    print(
        f"{date}: {count}"
    )


zf.close()


print("\n")
print("=" * 70)
print("INSPECTION COMPLETE")
print("=" * 70)