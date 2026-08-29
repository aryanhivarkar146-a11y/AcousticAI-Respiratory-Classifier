import zipfile
import tarfile
import io
import shutil
from pathlib import Path
from collections import Counter

import pandas as pd


# ============================================================
# PATHS
# ============================================================

ZIP_PATH = Path(
    r"C:\Users\aryan\Downloads\Coswara-Data-dataset-paper-publication.zip"
)

OUTPUT_DIR = Path(
    r".\results\option_b\raw\coswara"
)

MANIFEST_PATH = Path(
    r".\results\option_b\manifests\coswara_cough_manifest.csv"
)


# ============================================================
# SETTINGS
# ============================================================

TARGET_AUDIO = {
    "cough-heavy.wav",
    "cough-shallow.wav",
}


# ============================================================
# PREPARE DIRECTORIES
# ============================================================

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)

MANIFEST_PATH.parent.mkdir(
    parents=True,
    exist_ok=True,
)


# ============================================================
# OPEN ZIP
# ============================================================

print("=" * 70)
print("COSWARA COUGH EXTRACTION")
print("=" * 70)

print()
print("Opening archive...")

if not ZIP_PATH.exists():
    raise FileNotFoundError(
        f"Coswara ZIP not found:\n{ZIP_PATH}"
    )

zf = zipfile.ZipFile(
    ZIP_PATH,
    "r",
)

print(
    f"ZIP files: {len(zf.namelist()):,}"
)


# ============================================================
# LOAD METADATA
# ============================================================

COMBINED_CSV = (
    "iiscleap-Coswara-Data-bf300ae/"
    "combined_data.csv"
)

print()
print("Loading combined metadata...")

metadata = pd.read_csv(
    io.BytesIO(
        zf.read(COMBINED_CSV)
    )
)

metadata["id"] = (
    metadata["id"]
    .astype("string")
    .str.strip()
)

print(
    f"Metadata rows: {len(metadata):,}"
)

print(
    f"Unique IDs: "
    f"{metadata['id'].nunique():,}"
)


# ============================================================
# BUILD METADATA LOOKUP
# ============================================================

metadata_lookup = (
    metadata
    .drop_duplicates(
        subset=["id"]
    )
    .set_index("id")
    .to_dict(
        orient="index"
    )
)


# ============================================================
# FIND ARCHIVE PARTS
# ============================================================

names = zf.namelist()

tar_parts = {}

for name in names:

    lower = name.lower()

    if ".tar.gz." not in lower:
        continue

    pieces = name.split("/")

    if len(pieces) < 2:
        continue

    date_dir = pieces[-2]

    if not date_dir.isdigit():
        continue

    tar_parts.setdefault(
        date_dir,
        []
    ).append(name)


print()
print(
    f"Collection dates: "
    f"{len(tar_parts):,}"
)


# ============================================================
# MULTI-PART READER
# ============================================================

class MultiPartReader:

    def __init__(
        self,
        zip_file,
        part_names,
    ):

        self.zip_file = zip_file

        self.part_names = sorted(
            part_names,
            key=lambda x: x.rsplit(
                ".",
                1
            )[-1],
        )

        self.index = 0

        self.current = None

        self.position = 0

        self._open_next()


    def _open_next(self):

        if self.current is not None:

            self.current.close()

            self.current = None


        if self.index >= len(
            self.part_names
        ):

            return


        name = self.part_names[
            self.index
        ]

        self.current = (
            self.zip_file.open(
                name,
                "r",
            )
        )

        self.index += 1


    def read(self, size=-1):

        chunks = []

        remaining = size


        while self.current is not None:

            if size < 0:

                data = (
                    self.current.read()
                )

            else:

                data = (
                    self.current.read(
                        remaining
                    )
                )


            if data:

                chunks.append(
                    data
                )

                self.position += len(
                    data
                )

                if size >= 0:

                    remaining -= len(
                        data
                    )

                    if remaining <= 0:

                        break

            else:

                self._open_next()


        return b"".join(
            chunks
        )


    def tell(self):

        return self.position


    def seekable(self):

        return False


    def close(self):

        if self.current is not None:

            self.current.close()

            self.current = None


# ============================================================
# EXTRACTION
# ============================================================

manifest_rows = []

counts = Counter()

missing_metadata = []

failed = []

existing_files = set(
    p.name
    for p in OUTPUT_DIR.glob(
        "*.wav"
    )
)


print()
print("=" * 70)
print("EXTRACTING COUGH AUDIO")
print("=" * 70)


for date in sorted(
    tar_parts
):

    parts = tar_parts[
        date
    ]

    parts = sorted(
        parts,
        key=lambda x:
            x.rsplit(
                ".",
                1
            )[-1],
    )


    print(
        f"\nProcessing {date} "
        f"({len(parts)} archive parts)..."
    )


    reader = MultiPartReader(
        zf,
        parts,
    )


    try:

        with tarfile.open(
            fileobj=reader,
            mode="r|gz",
        ) as tar:

            for member in tar:

                if not member.isfile():
                    continue


                filename = Path(
                    member.name
                ).name.lower()


                if filename not in TARGET_AUDIO:
                    continue


                # ------------------------------------------------
                # Expected:
                #
                # 20200413/
                # participant_id/
                # cough-heavy.wav
                # ------------------------------------------------

                pieces = Path(
                    member.name
                ).parts


                if len(pieces) < 3:

                    failed.append(
                        (
                            member.name,
                            "Unexpected path structure",
                        )
                    )

                    continue


                date_from_path = pieces[-3]

                participant_id = pieces[-2]


                if participant_id not in metadata_lookup:

                    missing_metadata.append(
                        (
                            participant_id,
                            member.name,
                        )
                    )

                    continue


                # ------------------------------------------------
                # Extract audio
                # ------------------------------------------------

                source = tar.extractfile(
                    member
                )

                if source is None:

                    failed.append(
                        (
                            member.name,
                            "Could not read tar member",
                        )
                    )

                    continue


                # Use participant + date + cough type
                # so filenames are unique.

                cough_type = Path(
                    member.name
                ).stem.lower()


                output_name = (
                    f"{date_from_path}_"
                    f"{participant_id}_"
                    f"{cough_type}.wav"
                )


                output_path = (
                    OUTPUT_DIR
                    / output_name
                )


                # Avoid extracting twice if script
                # is accidentally restarted.

                if output_name not in existing_files:

                    with open(
                        output_path,
                        "wb",
                    ) as destination:

                        shutil.copyfileobj(
                            source,
                            destination,
                            length=1024 * 1024,
                        )

                source.close()


                # ------------------------------------------------
                # Metadata
                # ------------------------------------------------

                meta = metadata_lookup[
                    participant_id
                ]


                manifest_rows.append(
                    {
                        "dataset": "Coswara",

                        "participant_id":
                            participant_id,

                        "record_date":
                            date_from_path,

                        "audio_type":
                            cough_type,

                        "audio_path":
                            str(
                                output_path
                            ),

                        "covid_status":
                            meta.get(
                                "covid_status"
                            ),

                        "cough":
                            meta.get(
                                "cough"
                            ),

                        "fever":
                            meta.get(
                                "fever"
                            ),

                        "cold":
                            meta.get(
                                "cold"
                            ),

                        "asthma":
                            meta.get(
                                "asthma"
                            ),

                        "pneumonia":
                            meta.get(
                                "pneumonia"
                            ),

                        "others_resp":
                            meta.get(
                                "others_resp"
                            ),

                        "test_status":
                            meta.get(
                                "test_status"
                            ),
                    }
                )


                counts[
                    cough_type
                ] += 1


    except Exception as error:

        failed.append(
            (
                date,
                str(error),
            )
        )


    finally:

        reader.close()


# ============================================================
# SAVE MANIFEST
# ============================================================

manifest = pd.DataFrame(
    manifest_rows
)


if not manifest.empty:

    manifest = manifest.drop_duplicates(
        subset=[
            "participant_id",
            "record_date",
            "audio_type",
        ]
    )


manifest.to_csv(
    MANIFEST_PATH,
    index=False,
)


# ============================================================
# FINAL REPORT
# ============================================================

print()
print("=" * 70)
print("COSWARA COUGH EXTRACTION COMPLETE")
print("=" * 70)

print()
print(
    f"Extracted recordings: "
    f"{len(manifest):,}"
)


print()
print("AUDIO TYPE")
print("-" * 70)

if not manifest.empty:

    print(
        manifest[
            "audio_type"
        ].value_counts()
    )


print()
print(
    f"Unique participants: "
    f"{manifest['participant_id'].nunique():,}"
)


print()
print(
    f"Missing metadata IDs: "
    f"{len(missing_metadata):,}"
)


print(
    f"Failures: "
    f"{len(failed):,}"
)


print()
print(
    f"Manifest saved to:\n"
    f"{MANIFEST_PATH}"
)


print()
print(
    f"Audio saved to:\n"
    f"{OUTPUT_DIR}"
)


# ============================================================
# SHOW FAILURES
# ============================================================

if missing_metadata:

    print()
    print("=" * 70)
    print("FIRST 20 MISSING METADATA IDs")
    print("=" * 70)

    for item in missing_metadata[:20]:

        print(item)


if failed:

    print()
    print("=" * 70)
    print("FIRST 20 FAILURES")
    print("=" * 70)

    for item in failed[:20]:

        print(item)


zf.close()