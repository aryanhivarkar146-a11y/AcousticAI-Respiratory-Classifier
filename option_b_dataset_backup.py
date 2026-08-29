from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset


# ============================================================
# PATHS
# ============================================================

ICBHI_MANIFEST = Path(
    r".\results\option_b\manifests"
    r"\icbhi_mel_manifest.csv"
)

COSWARA_MANIFEST = Path(
    r".\results\option_b\manifests"
    r"\coswara_mel_manifest.csv"
)


# ============================================================
# LABEL MAPS
# ============================================================

ICBHI_LABELS = {
    "normal": 0,
    "wheeze": 1,
    "crackle": 2,
    "wheeze_crackle": 3,
}


COSWARA_LABELS = {
    "cough-heavy": 0,
    "cough-shallow": 1,
}


# ============================================================
# DATASET CLASS
# ============================================================

class AcousticDataset(Dataset):
    """
    Dataset loader for either ICBHI or Coswara.

    Each sample returns:

        {
            "x":        Mel tensor,
            "label":    integer class,
            "dataset":  dataset name,
            "index":    original manifest index,
        }

    Mel input shape:

        [1, 128, 188]

    """

    def __init__(
        self,
        dataframe,
        dataset_name,
        transform=None,
    ):

        self.df = (
            dataframe
            .reset_index(drop=True)
            .copy()
        )

        self.dataset_name = (
            dataset_name
        )

        self.transform = transform


        # ----------------------------------------------------
        # Select label column
        # ----------------------------------------------------

        if dataset_name == "icbhi":

            self.label_column = (
                "acoustic_class"
            )

            self.label_map = (
                ICBHI_LABELS
            )

            self.mel_column = (
                "mel_path"
            )


        elif dataset_name == "coswara":

            self.label_column = (
                "audio_type"
            )

            self.label_map = (
                COSWARA_LABELS
            )

            self.mel_column = (
                "mel_path"
            )


        else:

            raise ValueError(
                "dataset_name must be "
                "'icbhi' or 'coswara'"
            )


        # ----------------------------------------------------
        # Validate labels
        # ----------------------------------------------------

        unknown_labels = set(
            self.df[
                self.label_column
            ].dropna().unique()
        ) - set(
            self.label_map.keys()
        )


        if unknown_labels:

            raise ValueError(
                f"Unknown labels in "
                f"{dataset_name}: "
                f"{unknown_labels}"
            )


    def __len__(self):

        return len(
            self.df
        )


    def __getitem__(
        self,
        index
    ):

        row = self.df.iloc[
            index
        ]


        # ----------------------------------------------------
        # Load Mel
        # ----------------------------------------------------

        mel_path = Path(
            row[
                self.mel_column
            ]
        )

        mel = np.load(
            mel_path
        )


        # ----------------------------------------------------
        # Safety checks
        # ----------------------------------------------------

        if mel.shape != (
            128,
            188
        ):

            raise ValueError(
                f"Unexpected Mel shape "
                f"{mel.shape} at "
                f"{mel_path}"
            )


        if mel.dtype != np.float32:

            mel = mel.astype(
                np.float32
            )


        if not np.isfinite(
            mel
        ).all():

            raise ValueError(
                f"NaN/Inf found in "
                f"{mel_path}"
            )


        # ----------------------------------------------------
        # Convert to tensor
        #
        # [128,188]
        #      ↓
        # [1,128,188]
        # ----------------------------------------------------

        x = torch.from_numpy(
            mel
        ).unsqueeze(
            0
        )


        # ----------------------------------------------------
        # Optional transform
        # ----------------------------------------------------

        if self.transform is not None:

            x = self.transform(
                x
            )


        # ----------------------------------------------------
        # Label
        # ----------------------------------------------------

        label_name = row[
            self.label_column
        ]

        label = self.label_map[
            label_name
        ]


        # ----------------------------------------------------
        # Return sample
        # ----------------------------------------------------

        return {
            "x": x,

            "label": torch.tensor(
                label,
                dtype=torch.long
            ),

            "dataset":
                self.dataset_name,

            "index":
                index,

            "participant_id":
                str(
                    row[
                        "patient_id"
                    ]
                    if self.dataset_name
                    == "icbhi"
                    else row[
                        "participant_id"
                    ]
                ),
        }


# ============================================================
# MANIFEST LOADING
# ============================================================

def load_manifests():

    """
    Load both audited manifests.

    Returns:

        icbhi_df
        coswara_df
    """

    if not ICBHI_MANIFEST.exists():

        raise FileNotFoundError(
            f"ICBHI manifest not found:\n"
            f"{ICBHI_MANIFEST}"
        )


    if not COSWARA_MANIFEST.exists():

        raise FileNotFoundError(
            f"Coswara manifest not found:\n"
            f"{COSWARA_MANIFEST}"
        )


    icbhi_df = pd.read_csv(
        ICBHI_MANIFEST
    )

    coswara_df = pd.read_csv(
        COSWARA_MANIFEST
    )


    return (
        icbhi_df,
        coswara_df
    )


# ============================================================
# SPLIT DATAFRAMES
# ============================================================

def get_split(
    dataframe,
    split,
):

    allowed = {
        "train",
        "validation",
        "test",
    }


    if split not in allowed:

        raise ValueError(
            f"Invalid split: {split}"
        )


    return (
        dataframe[
            dataframe["split"]
            == split
        ]
        .reset_index(
            drop=True
        )
    )


# ============================================================
# BUILD DATASETS
# ============================================================

def build_datasets(
    split="train"
):

    icbhi_df, coswara_df = (
        load_manifests()
    )


    icbhi_split = get_split(
        icbhi_df,
        split
    )

    coswara_split = get_split(
        coswara_df,
        split
    )


    icbhi_dataset = AcousticDataset(
        icbhi_split,
        dataset_name="icbhi",
    )

    coswara_dataset = AcousticDataset(
        coswara_split,
        dataset_name="coswara",
    )


    return (
        icbhi_dataset,
        coswara_dataset
    )


# ============================================================
# DATASET SUMMARY
# ============================================================

def print_dataset_summary():

    icbhi_df, coswara_df = (
        load_manifests()
    )


    print(
        "=" * 70
    )

    print(
        "OPTION B DATASET SUMMARY"
    )

    print(
        "=" * 70
    )


    print()
    print(
        "ICBHI"
    )

    print(
        f"Total: "
        f"{len(icbhi_df):,}"
    )

    print(
        icbhi_df[
            "split"
        ].value_counts()
    )

    print()

    print(
        icbhi_df[
            "acoustic_class"
        ].value_counts()
    )


    print()
    print(
        "COSWARA"
    )

    print(
        f"Total: "
        f"{len(coswara_df):,}"
    )

    print(
        coswara_df[
            "split"
        ].value_counts()
    )

    print()

    print(
        coswara_df[
            "audio_type"
        ].value_counts()
    )


# ============================================================
# TEST LOADER
# ============================================================

if __name__ == "__main__":

    print_dataset_summary()


    print()
    print(
        "=" * 70
    )

    print(
        "TESTING TRAIN DATASETS"
    )

    print(
        "=" * 70
    )


    icbhi_train, coswara_train = (
        build_datasets(
            split="train"
        )
    )


    print()
    print(
        f"ICBHI train samples: "
        f"{len(icbhi_train):,}"
    )

    print(
        f"Coswara train samples: "
        f"{len(coswara_train):,}"
    )


    # --------------------------------------------------------
    # Test ICBHI sample
    # --------------------------------------------------------

    sample = (
        icbhi_train[0]
    )


    print()
    print(
        "ICBHI sample:"
    )

    print(
        f"x shape: "
        f"{tuple(sample['x'].shape)}"
    )

    print(
        f"x dtype: "
        f"{sample['x'].dtype}"
    )

    print(
        f"label: "
        f"{sample['label']}"
    )

    print(
        f"dataset: "
        f"{sample['dataset']}"
    )

    print(
        f"participant: "
        f"{sample['participant_id']}"
    )


    # --------------------------------------------------------
    # Test Coswara sample
    # --------------------------------------------------------

    sample = (
        coswara_train[0]
    )


    print()
    print(
        "Coswara sample:"
    )

    print(
        f"x shape: "
        f"{tuple(sample['x'].shape)}"
    )

    print(
        f"x dtype: "
        f"{sample['x'].dtype}"
    )

    print(
        f"label: "
        f"{sample['label']}"
    )

    print(
        f"dataset: "
        f"{sample['dataset']}"
    )

    print(
        f"participant: "
        f"{sample['participant_id']}"
    )


    print()
    print(
        "=" * 70
    )

    print(
        "DATASET LOADER TEST COMPLETE"
    )

    print(
        "=" * 70
    )