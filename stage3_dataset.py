from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader


# ============================================================
# PATHS
# ============================================================

MANIFEST = Path(
    r".\results\stage3_final_split.csv"
)


# ============================================================
# DATA SETTINGS
# ============================================================

N_MELS = 128
TARGET_FRAMES = 256

BATCH_SIZE = 16


# ============================================================
# LOAD MANIFEST
# ============================================================

print("Loading Stage 3 split...")

df = pd.read_csv(MANIFEST)

print(
    f"Total recordings: {len(df):,}"
)

print()
print(
    df["split"].value_counts()
)


# ============================================================
# DATASET
# ============================================================

class CoughMelDataset(Dataset):

    def __init__(
        self,
        dataframe,
        target_frames=TARGET_FRAMES,
    ):

        self.df = dataframe.reset_index(
            drop=True
        )

        self.target_frames = target_frames


    def __len__(self):

        return len(self.df)


    def _fix_time_dimension(
        self,
        mel,
    ):

        # Expected:
        # (128, time)

        if mel.shape[0] != N_MELS:

            raise ValueError(
                f"Expected {N_MELS} Mel bands, "
                f"got {mel.shape}"
            )


        current_frames = mel.shape[1]


        # ----------------------------------------------------
        # If too long -> center crop
        # ----------------------------------------------------

        if current_frames > self.target_frames:

            start = (
                current_frames
                - self.target_frames
            ) // 2

            mel = mel[
                :,
                start:start + self.target_frames
            ]


        # ----------------------------------------------------
        # If too short -> zero padding
        # ----------------------------------------------------

        elif current_frames < self.target_frames:

            padding = (
                self.target_frames
                - current_frames
            )

            left = padding // 2
            right = padding - left

            mel = np.pad(
                mel,
                (
                    (0, 0),
                    (left, right),
                ),
                mode="constant",
                constant_values=mel.min(),
            )


        return mel


    def __getitem__(self, index):

        row = self.df.iloc[index]


        # ----------------------------------------------------
        # Load Mel spectrogram
        # ----------------------------------------------------

        mel_path = Path(
            row["mel_path"]
        )

        mel = np.load(
            mel_path
        ).astype(
            np.float32
        )


        # ----------------------------------------------------
        # Fix shape
        # ----------------------------------------------------

        mel = self._fix_time_dimension(
            mel
        )


        # ----------------------------------------------------
        # Normalize per recording
        # ----------------------------------------------------

        mean = mel.mean()
        std = mel.std()

        if std > 1e-6:

            mel = (
                mel - mean
            ) / std

        else:

            mel = (
                mel - mean
            )


        # ----------------------------------------------------
        # Convert to PyTorch tensor
        #
        # CNN expects:
        # [channels, height, width]
        #
        # We have one audio channel.
        # ----------------------------------------------------

        mel = torch.from_numpy(
            mel
        ).unsqueeze(
            0
        )


        # ----------------------------------------------------
        # Label
        #
        # dry = 0
        # wet = 1
        # ----------------------------------------------------

        label = torch.tensor(
            int(row["label"]),
            dtype=torch.long,
        )


        return mel, label


# ============================================================
# CREATE DATASETS
# ============================================================

train_df = df[
    df["split"] == "train"
].copy()

validation_df = df[
    df["split"] == "validation"
].copy()

test_df = df[
    df["split"] == "test"
].copy()


train_dataset = CoughMelDataset(
    train_df
)

validation_dataset = CoughMelDataset(
    validation_df
)

test_dataset = CoughMelDataset(
    test_df
)


# ============================================================
# DATA LOADERS
# ============================================================

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0,
)

validation_loader = DataLoader(
    validation_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0,
)

test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0,
)


# ============================================================
# VERIFY ONE SAMPLE
# ============================================================

print()
print("=" * 60)
print("SINGLE SAMPLE TEST")
print("=" * 60)

sample_x, sample_y = (
    train_dataset[0]
)

print(
    "Input shape:",
    tuple(sample_x.shape)
)

print(
    "Label:",
    sample_y.item()
)

print(
    "Input dtype:",
    sample_x.dtype
)


# ============================================================
# VERIFY ONE BATCH
# ============================================================

print()
print("=" * 60)
print("BATCH TEST")
print("=" * 60)

batch_x, batch_y = next(
    iter(train_loader)
)

print(
    "Batch input shape:",
    tuple(batch_x.shape)
)

print(
    "Batch labels:",
    batch_y.tolist()
)

print(
    "Batch dtype:",
    batch_x.dtype
)


# ============================================================
# CHECK LABEL COUNTS
# ============================================================

print()
print("=" * 60)
print("DATASET SUMMARY")
print("=" * 60)

print(
    f"Train samples:      "
    f"{len(train_dataset):,}"
)

print(
    f"Validation samples: "
    f"{len(validation_dataset):,}"
)

print(
    f"Test samples:       "
    f"{len(test_dataset):,}"
)


print()
print(
    "Train labels:"
)

print(
    train_df[
        "consensus_label"
    ].value_counts()
)


print()
print(
    "Validation labels:"
)

print(
    validation_df[
        "consensus_label"
    ].value_counts()
)


print()
print(
    "Test labels:"
)

print(
    test_df[
        "consensus_label"
    ].value_counts()
)


# ============================================================
# FINAL MESSAGE
# ============================================================

print()
print("=" * 60)
print("STAGE 3.3 DATASET CHECK COMPLETE")
print("=" * 60)

print()
print(
    "Expected single input shape:"
)

print(
    "(1, 128, 256)"
)

print()
print(
    "Expected batch shape:"
)

print(
    f"({BATCH_SIZE}, 1, 128, 256)"
)

print()
print(
    "The dataset is ready for CNN training."
)