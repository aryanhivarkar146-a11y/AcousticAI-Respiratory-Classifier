from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader


# ============================================================
# PATHS
# ============================================================

COUGHVID_MANIFEST = Path(
    r".\results\coughvid_pretraining\manifests"
    r"\coughvid_pretraining_manifest.csv"
)


# ============================================================
# LABEL MAP
# ============================================================

COUGHVID_LABELS = {
    "dry": 0,
    "wet": 1,
}


# ============================================================
# DATASET CLASS
# ============================================================

class CoughVIDPretrainDataset(Dataset):
    """
    Dataset loader for CougVID pretraining (dry vs wet cough).

    Each sample returns:

        {
            "x":     Mel tensor [1, 128, 188],
            "label": integer class (0=dry, 1=wet),
            "uuid":  original uuid,
        }

    """

    def __init__(
        self,
        dataframe,
        transform=None,
    ):

        self.df = (
            dataframe
            .reset_index(drop=True)
            .copy()
        )

        self.transform = transform

        self.label_column = "cough_label"
        self.label_map = COUGHVID_LABELS
        self.mel_column = "mel_path"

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
                f"Unknown labels in CougVID: "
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

            "uuid": str(
                row["uuid"]
            ),
        }


# ============================================================
# MANIFEST LOADING
# ============================================================

def load_coughvid_manifest():

    if not COUGHVID_MANIFEST.exists():

        raise FileNotFoundError(
            f"CougVID manifest not found:\n"
            f"{COUGHVID_MANIFEST}"
        )

    df = pd.read_csv(
        COUGHVID_MANIFEST
    )

    return df


# ============================================================
# SPLIT DATAFRAME
# ============================================================

def get_coughvid_split(
    dataframe,
    split,
    train_ratio=0.8,
    val_ratio=0.1,
    seed=42,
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

    # --------------------------------------------------------
    # Participant-level split using UUID hash for consistency
    # --------------------------------------------------------

    # We don't have explicit participant IDs in CougVID,
    # so we use a hash-based split on UUID to ensure
    # consistent participant-level separation.

    uuids = dataframe["uuid"].unique()

    # Deterministic shuffle
    rng = np.random.RandomState(seed)
    rng.shuffle(uuids)

    n_total = len(uuids)
    n_train = int(n_total * train_ratio)
    n_val = int(n_total * val_ratio)

    train_uuids = set(uuids[:n_train])
    val_uuids = set(uuids[n_train:n_train + n_val])
    test_uuids = set(uuids[n_train + n_val:])

    if split == "train":
        split_uuids = train_uuids
    elif split == "validation":
        split_uuids = val_uuids
    else:
        split_uuids = test_uuids

    split_df = dataframe[
        dataframe["uuid"].isin(split_uuids)
    ].reset_index(drop=True)

    return split_df


# ============================================================
# BUILD DATASETS
# ============================================================

def build_coughvid_datasets(
    split="train",
    train_ratio=0.8,
    val_ratio=0.1,
    seed=42,
):

    df = load_coughvid_manifest()

    split_df = get_coughvid_split(
        df,
        split,
        train_ratio=train_ratio,
        val_ratio=val_ratio,
        seed=seed,
    )

    dataset = CoughVIDPretrainDataset(
        split_df,
        transform=None,
    )

    return dataset


# ============================================================
# DATASET SUMMARY
# ============================================================

def print_coughvid_summary():

    df = load_coughvid_manifest()

    print(
        "=" * 70
    )

    print(
        "COUGHVID PRETRAINING DATASET SUMMARY"
    )

    print(
        "=" * 70
    )

    print()
    print(
        f"Total recordings: "
        f"{len(df):,}"
    )

    print()
    print(
        "Label distribution:"
    )

    print(
        df["cough_label"].value_counts().to_string()
    )

    # Check participant-level splits
    uuids = df["uuid"].unique()
    print()
    print(f"Unique UUIDs: {len(uuids):,}")

    # Show splits
    for split_name in ["train", "validation", "test"]:
        split_df = get_coughvid_split(df, split_name)
        print(f"  {split_name}: {len(split_df):,} recordings, {split_df['uuid'].nunique()} UUIDs")


# ============================================================
# TEST LOADER
# ============================================================

if __name__ == "__main__":

    print_coughvid_summary()

    print()
    print(
        "=" * 70
    )

    print(
        "TESTING TRAIN DATASET"
    )

    print(
        "=" * 70
    )

    train_dataset = build_coughvid_datasets(split="train")
    val_dataset = build_coughvid_datasets(split="validation")
    test_dataset = build_coughvid_datasets(split="test")

    print()
    print(
        f"Train samples: "
        f"{len(train_dataset):,}"
    )

    print(
        f"Validation samples: "
        f"{len(val_dataset):,}"
    )

    print(
        f"Test samples: "
        f"{len(test_dataset):,}"
    )

    # --------------------------------------------------------
    # Test sample
    # --------------------------------------------------------

    sample = train_dataset[0]

    print()
    print(
        "Sample:"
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
        f"uuid: "
        f"{sample['uuid']}"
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