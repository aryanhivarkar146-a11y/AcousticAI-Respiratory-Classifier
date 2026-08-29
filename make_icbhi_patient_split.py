from pathlib import Path

import numpy as np
import pandas as pd


# ============================================================
# PATHS
# ============================================================

INPUT_FILE = Path(
    r".\results\option_b\manifests\icbhi_cycle_manifest.csv"
)

OUTPUT_FILE = Path(
    r".\results\option_b\manifests"
    r"\icbhi_cycle_manifest_split.csv"
)


# ============================================================
# SETTINGS
# ============================================================

RANDOM_STATE = 42

TRAIN_PATIENTS = 101
VALIDATION_PATIENTS = 12
TEST_PATIENTS = 13

CLASS_ORDER = [
    "normal",
    "wheeze",
    "crackle",
    "wheeze_crackle",
]


# ============================================================
# LOAD DATA
# ============================================================

df = pd.read_csv(
    INPUT_FILE
)

print("=" * 70)
print("ICBHI PATIENT-LEVEL SPLIT")
print("=" * 70)

print()
print(
    f"Total cycles: "
    f"{len(df):,}"
)

print(
    f"Unique patients: "
    f"{df['patient_id'].nunique():,}"
)


# ============================================================
# PATIENT-LEVEL CLASS COUNTS
# ============================================================

patient_counts = (
    pd.crosstab(
        df["patient_id"],
        df["acoustic_class"],
    )
    .reindex(
        columns=CLASS_ORDER,
        fill_value=0,
    )
)


# ============================================================
# PATIENT IDS
# ============================================================

patients = (
    patient_counts.index
    .to_numpy()
)


# ============================================================
# RANDOMIZED PATIENT ORDER
# ============================================================

rng = np.random.default_rng(
    RANDOM_STATE
)

patients = patients.copy()

rng.shuffle(
    patients
)


# ============================================================
# TARGET CLASS PROPORTIONS
# ============================================================

total_class_counts = (
    patient_counts[
        CLASS_ORDER
    ]
    .sum()
    .to_numpy(
        dtype=float
    )
)

total_cycles = (
    total_class_counts.sum()
)


target_train = (
    total_class_counts
    * 0.80
)

target_validation = (
    total_class_counts
    * 0.10
)

target_test = (
    total_class_counts
    * 0.10
)


# ============================================================
# GREEDY SPLIT FUNCTION
# ============================================================

def choose_split(
    current_counts,
    target_counts,
    current_patient_count,
    target_patient_count,
    patient_counts_array,
):

    if (
        current_patient_count
        >= target_patient_count
    ):
        return None

    before_error = np.sum(
        np.abs(
            current_counts
            - target_counts
        )
    )

    after_counts = (
        current_counts
        + patient_counts_array
    )

    after_error = np.sum(
        np.abs(
            after_counts
            - target_counts
        )
    )

    improvement = (
        before_error
        - after_error
    )

    return improvement


# ============================================================
# INITIALIZE SPLITS
# ============================================================

splits = {
    "train": [],
    "validation": [],
    "test": [],
}

split_counts = {
    "train": np.zeros(
        len(CLASS_ORDER)
    ),
    "validation": np.zeros(
        len(CLASS_ORDER)
    ),
    "test": np.zeros(
        len(CLASS_ORDER)
    ),
}

split_targets = {
    "train": target_train,
    "validation": target_validation,
    "test": target_test,
}

split_patient_targets = {
    "train": TRAIN_PATIENTS,
    "validation": VALIDATION_PATIENTS,
    "test": TEST_PATIENTS,
}


# ============================================================
# ASSIGN PATIENTS
# ============================================================
#
# Large / unusual patients are assigned first.
# This prevents patients such as 130 and 156 from
# accidentally dominating one small split.
# ============================================================

patient_sizes = (
    patient_counts[
        CLASS_ORDER
    ]
    .sum(axis=1)
)


patients = sorted(
    patients,
    key=lambda p: patient_sizes[p],
    reverse=True,
)


for patient in patients:

    patient_vector = (
        patient_counts
        .loc[
            patient,
            CLASS_ORDER,
        ]
        .to_numpy(
            dtype=float
        )
    )

    candidates = []

    for split_name in [
        "train",
        "validation",
        "test",
    ]:

        current_patient_count = len(
            splits[split_name]
        )

        target_patient_count = (
            split_patient_targets[
                split_name
            ]
        )

        if (
            current_patient_count
            >= target_patient_count
        ):
            continue

        current_counts = (
            split_counts[
                split_name
            ]
        )

        target_counts = (
            split_targets[
                split_name
            ]
        )

        improvement = choose_split(
            current_counts,
            target_counts,
            current_patient_count,
            target_patient_count,
            patient_vector,
        )

        candidates.append(
            (
                improvement,
                split_name,
            )
        )

    # Choose the split that most improves
    # class balance.
    candidates.sort(
        key=lambda x: x[0],
        reverse=True,
    )

    selected_split = candidates[0][1]

    splits[
        selected_split
    ].append(
        patient
    )

    split_counts[
        selected_split
    ] += patient_vector


# ============================================================
# ASSIGN SPLIT COLUMN
# ============================================================

patient_to_split = {}

for split_name, patient_list in splits.items():

    for patient in patient_list:

        patient_to_split[
            patient
        ] = split_name


df["split"] = (
    df["patient_id"]
    .map(patient_to_split)
)


# ============================================================
# VERIFY ALL PATIENTS ASSIGNED
# ============================================================

if df["split"].isna().any():

    missing_patients = (
        df.loc[
            df["split"].isna(),
            "patient_id",
        ]
        .unique()
    )

    raise RuntimeError(
        "Some patients were not assigned: "
        f"{missing_patients}"
    )


# ============================================================
# VERIFY PATIENT LEAKAGE
# ============================================================

train_patients = set(
    df.loc[
        df["split"] == "train",
        "patient_id",
    ]
)

validation_patients = set(
    df.loc[
        df["split"] == "validation",
        "patient_id",
    ]
)

test_patients = set(
    df.loc[
        df["split"] == "test",
        "patient_id",
    ]
)


assert train_patients.isdisjoint(
    validation_patients
)

assert train_patients.isdisjoint(
    test_patients
)

assert validation_patients.isdisjoint(
    test_patients
)


# ============================================================
# SAVE
# ============================================================

df.to_csv(
    OUTPUT_FILE,
    index=False,
)


# ============================================================
# REPORT
# ============================================================

print()
print("=" * 70)
print("SPLIT SUMMARY")
print("=" * 70)


for split_name in [
    "train",
    "validation",
    "test",
]:

    split_df = df[
        df["split"] == split_name
    ]

    print()
    print(
        split_name.upper()
    )

    print(
        f"Patients: "
        f"{split_df['patient_id'].nunique():,}"
    )

    print(
        f"Cycles: "
        f"{len(split_df):,}"
    )

    print()
    print(
        split_df[
            "acoustic_class"
        ]
        .value_counts()
        .reindex(
            CLASS_ORDER,
            fill_value=0,
        )
    )


# ============================================================
# LEAKAGE CHECK
# ============================================================

print()
print("=" * 70)
print("PATIENT LEAKAGE CHECK")
print("=" * 70)

print(
    f"Train ∩ Validation: "
    f"{len(train_patients & validation_patients)}"
)

print(
    f"Train ∩ Test: "
    f"{len(train_patients & test_patients)}"
)

print(
    f"Validation ∩ Test: "
    f"{len(validation_patients & test_patients)}"
)


# ============================================================
# FINAL FILE
# ============================================================

print()
print(
    f"Saved to:\n"
    f"{OUTPUT_FILE}"
)