from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from torch.utils.data import Dataset, DataLoader

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
)


# ============================================================
# CONFIGURATION
# ============================================================

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

N_MELS = 128
TARGET_FRAMES = 256

BATCH_SIZE = 16

SPLIT_FILE = Path(
    r".\results\stage3_final_split.csv"
)

MODEL_PATH = Path(
    r".\results\stage3_model\best_cough_cnn.pt"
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


    def _fix_time_dimension(self, mel):

        if mel.shape[0] != N_MELS:

            raise ValueError(
                f"Expected {N_MELS} Mel bands, "
                f"got {mel.shape}"
            )


        current_frames = mel.shape[1]


        # Crop long recordings
        if current_frames > self.target_frames:

            start = (
                current_frames
                - self.target_frames
            ) // 2

            mel = mel[
                :,
                start:start + self.target_frames
            ]


        # Pad short recordings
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
                constant_values=float(mel.min()),
            )


        return mel


    def __getitem__(self, index):

        row = self.df.iloc[index]

        mel_path = Path(
            row["mel_path"]
        )

        if not mel_path.exists():

            raise FileNotFoundError(
                f"Mel file not found: {mel_path}"
            )


        mel = np.load(
            mel_path
        ).astype(
            np.float32
        )


        mel = self._fix_time_dimension(
            mel
        )


        # Per-recording normalization
        mean = mel.mean()
        std = mel.std()

        if std > 1e-6:

            mel = (
                mel - mean
            ) / std

        else:

            mel = mel - mean


        # (128, 256)
        # ->
        # (1, 128, 256)

        mel = torch.from_numpy(
            mel
        ).unsqueeze(0)


        label = torch.tensor(
            int(row["label"]),
            dtype=torch.long,
        )


        return mel, label


# ============================================================
# CNN MODEL
# ============================================================

class CoughCNN(nn.Module):

    def __init__(self):

        super().__init__()


        self.features = nn.Sequential(

            nn.Conv2d(
                1,
                16,
                kernel_size=3,
                padding=1,
            ),

            nn.BatchNorm2d(16),

            nn.ReLU(),

            nn.MaxPool2d(2),


            nn.Conv2d(
                16,
                32,
                kernel_size=3,
                padding=1,
            ),

            nn.BatchNorm2d(32),

            nn.ReLU(),

            nn.MaxPool2d(2),


            nn.Conv2d(
                32,
                64,
                kernel_size=3,
                padding=1,
            ),

            nn.BatchNorm2d(64),

            nn.ReLU(),

            nn.MaxPool2d(2),


            nn.Conv2d(
                64,
                128,
                kernel_size=3,
                padding=1,
            ),

            nn.BatchNorm2d(128),

            nn.ReLU(),

        )


        self.pool = nn.AdaptiveAvgPool2d(
            (1, 1)
        )


        self.classifier = nn.Sequential(

            nn.Flatten(),

            nn.Dropout(),

            nn.Linear(
                128,
                2
            ),

        )


    def forward(self, x):

        x = self.features(x)

        x = self.pool(x)

        x = self.classifier(x)

        return x


# ============================================================
# LOAD DATA
# ============================================================

print()
print("=" * 70)
print("STAGE 3.5 — EVALUATION ONLY")
print("=" * 70)

print()
print("Device:", DEVICE)

df = pd.read_csv(
    SPLIT_FILE
)

test_df = df[
    df["split"] == "test"
].copy()

print()
print("Test recordings:", len(test_df))

print()
print("Test class distribution:")

print(
    test_df["label"]
    .value_counts()
    .sort_index()
)


# ============================================================
# DATA LOADER
# ============================================================

test_dataset = CoughMelDataset(
    test_df
)

test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
)


# ============================================================
# LOAD MODEL
# ============================================================

print()
print("Loading saved best model...")

checkpoint = torch.load(
    MODEL_PATH,
    map_location=DEVICE,
)

model = CoughCNN()

model.load_state_dict(
    checkpoint[
        "model_state_dict"
    ]
)

model.to(DEVICE)

model.eval()

print("Model loaded successfully.")


# ============================================================
# EVALUATION
# ============================================================

all_labels = []
all_predictions = []
all_probabilities = []

running_loss = 0.0

criterion = nn.CrossEntropyLoss()


with torch.no_grad():

    for batch_x, batch_y in test_loader:

        batch_x = batch_x.to(
            DEVICE
        )

        batch_y = batch_y.to(
            DEVICE
        )


        logits = model(
            batch_x
        )


        loss = criterion(
            logits,
            batch_y
        )


        running_loss += (
            loss.item()
            * batch_x.size(0)
        )


        probabilities = torch.softmax(
            logits,
            dim=1,
        )[:, 1]


        predictions = logits.argmax(
            dim=1
        )


        all_labels.extend(
            batch_y.cpu().numpy()
        )

        all_predictions.extend(
            predictions.cpu().numpy()
        )

        all_probabilities.extend(
            probabilities.cpu().numpy()
        )


# ============================================================
# METRICS
# ============================================================

test_loss = (
    running_loss
    / len(test_dataset)
)

accuracy = accuracy_score(
    all_labels,
    all_predictions,
)

balanced_accuracy = (
    balanced_accuracy_score(
        all_labels,
        all_predictions,
    )
)

precision = precision_score(
    all_labels,
    all_predictions,
    zero_division=0,
)

recall = recall_score(
    all_labels,
    all_predictions,
    zero_division=0,
)

f1 = f1_score(
    all_labels,
    all_predictions,
    zero_division=0,
)

try:

    auc = roc_auc_score(
        all_labels,
        all_probabilities,
    )

except ValueError:

    auc = float("nan")


cm = confusion_matrix(
    all_labels,
    all_predictions,
    labels=[0, 1],
)


tn, fp, fn, tp = cm.ravel()


if (tn + fp) > 0:

    specificity = (
        tn / (tn + fp)
    )

else:

    specificity = 0.0


# ============================================================
# RESULTS
# ============================================================

print()
print("=" * 70)
print("TEST RESULTS")
print("=" * 70)

print()
print(
    f"Test loss:              {test_loss:.4f}"
)

print(
    f"Accuracy:               {accuracy:.4f}"
)

print(
    f"Balanced accuracy:      {balanced_accuracy:.4f}"
)

print(
    f"Precision (wet):        {precision:.4f}"
)

print(
    f"Recall (wet):           {recall:.4f}"
)

print(
    f"Specificity (dry):      {specificity:.4f}"
)

print(
    f"F1 (wet):               {f1:.4f}"
)

print(
    f"ROC-AUC:                {auc:.4f}"
)


# ============================================================
# CONFUSION MATRIX
# ============================================================

print()
print("Confusion matrix:")
print()
print(cm)

print()
print("Rows = actual")
print("Columns = predicted")

print()
print("             Pred Dry   Pred Wet")

print(
    f"Actual Dry   {cm[0, 0]:9d}   {cm[0, 1]:9d}"
)

print(
    f"Actual Wet   {cm[1, 0]:9d}   {cm[1, 1]:9d}"
)


# ============================================================
# PREDICTION DISTRIBUTION
# ============================================================

print()
print("Prediction distribution:")

unique, counts = np.unique(
    all_predictions,
    return_counts=True,
)

for label, count in zip(
    unique,
    counts,
):

    name = (
        "Dry"
        if label == 0
        else "Wet"
    )

    print(
        f"Predicted {name}: {count}"
    )


print()
print("=" * 70)
print("EVALUATION COMPLETE")
print("=" * 70)