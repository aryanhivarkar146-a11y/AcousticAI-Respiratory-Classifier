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

            # Block 1

            nn.Conv2d(
                1,
                16,
                kernel_size=3,
                padding=1,
            ),

            nn.BatchNorm2d(16),

            nn.ReLU(),

            nn.MaxPool2d(2),


            # Block 2

            nn.Conv2d(
                16,
                32,
                kernel_size=3,
                padding=1,
            ),

            nn.BatchNorm2d(32),

            nn.ReLU(),

            nn.MaxPool2d(2),


            # Block 3

            nn.Conv2d(
                32,
                64,
                kernel_size=3,
                padding=1,
            ),

            nn.BatchNorm2d(64),

            nn.ReLU(),

            nn.MaxPool2d(2),


            # Block 4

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
print("STAGE 3.5 — THRESHOLD ANALYSIS")
print("=" * 70)

print()
print("Device:", DEVICE)

df = pd.read_csv(
    SPLIT_FILE
)


validation_df = df[
    df["split"] == "validation"
].copy()


test_df = df[
    df["split"] == "test"
].copy()


print()
print(
    f"Validation recordings: {len(validation_df)}"
)

print(
    f"Test recordings:       {len(test_df)}"
)


print()
print("Validation distribution:")

print(
    validation_df["label"]
    .value_counts()
    .sort_index()
)


print()
print("Test distribution:")

print(
    test_df["label"]
    .value_counts()
    .sort_index()
)


# ============================================================
# DATA LOADERS
# ============================================================

validation_dataset = CoughMelDataset(
    validation_df
)

test_dataset = CoughMelDataset(
    test_df
)


validation_loader = DataLoader(
    validation_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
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
# GET PROBABILITIES
# ============================================================

def get_predictions(loader):

    labels = []
    probabilities = []

    with torch.no_grad():

        for batch_x, batch_y in loader:

            batch_x = batch_x.to(
                DEVICE
            )

            logits = model(
                batch_x
            )

            wet_probability = torch.softmax(
                logits,
                dim=1,
            )[:, 1]


            labels.extend(
                batch_y.numpy()
            )

            probabilities.extend(
                wet_probability
                .cpu()
                .numpy()
            )


    return (
        np.array(labels),
        np.array(probabilities),
    )


# ============================================================
# VALIDATION PROBABILITIES
# ============================================================

print()
print("=" * 70)
print("COLLECTING VALIDATION PROBABILITIES")
print("=" * 70)

validation_labels, validation_probabilities = (
    get_predictions(
        validation_loader
    )
)


# ============================================================
# THRESHOLD ANALYSIS
# ============================================================

thresholds = np.arange(
    0.30,
    0.71,
    0.05
)


results = []


print()
print("=" * 70)
print("VALIDATION THRESHOLD ANALYSIS")
print("=" * 70)

print()

print(
    "Threshold | Balanced Acc | Precision | Recall | F1"
)

print(
    "-" * 58
)


for threshold in thresholds:

    validation_predictions = (
        validation_probabilities
        >= threshold
    ).astype(int)


    balanced_accuracy = (
        balanced_accuracy_score(
            validation_labels,
            validation_predictions,
        )
    )


    precision = precision_score(
        validation_labels,
        validation_predictions,
        zero_division=0,
    )


    recall = recall_score(
        validation_labels,
        validation_predictions,
        zero_division=0,
    )


    f1 = f1_score(
        validation_labels,
        validation_predictions,
        zero_division=0,
    )


    results.append(
        {
            "threshold": threshold,
            "balanced_accuracy":
                balanced_accuracy,
            "precision":
                precision,
            "recall":
                recall,
            "f1":
                f1,
        }
    )


    print(
        f"{threshold:9.2f} | "
        f"{balanced_accuracy:13.4f} | "
        f"{precision:9.4f} | "
        f"{recall:6.4f} | "
        f"{f1:6.4f}"
    )


results_df = pd.DataFrame(
    results
)


# ============================================================
# SELECT BEST THRESHOLD
# ============================================================

best_row = results_df.loc[
    results_df[
        "balanced_accuracy"
    ].idxmax()
]


best_threshold = float(
    best_row["threshold"]
)


print()
print("=" * 70)
print("BEST VALIDATION THRESHOLD")
print("=" * 70)

print()

print(
    f"Best threshold:       {best_threshold:.2f}"
)

print(
    f"Balanced accuracy:    "
    f"{best_row['balanced_accuracy']:.4f}"
)

print(
    f"Precision (wet):      "
    f"{best_row['precision']:.4f}"
)

print(
    f"Recall (wet):         "
    f"{best_row['recall']:.4f}"
)

print(
    f"F1 (wet):             "
    f"{best_row['f1']:.4f}"
)


# ============================================================
# FINAL TEST EVALUATION
# ============================================================

print()
print("=" * 70)
print("FINAL TEST EVALUATION")
print("=" * 70)


test_labels, test_probabilities = (
    get_predictions(
        test_loader
    )
)


# Apply selected validation threshold

test_predictions = (
    test_probabilities
    >= best_threshold
).astype(int)


accuracy = accuracy_score(
    test_labels,
    test_predictions,
)


balanced_accuracy = (
    balanced_accuracy_score(
        test_labels,
        test_predictions,
    )
)


precision = precision_score(
    test_labels,
    test_predictions,
    zero_division=0,
)


recall = recall_score(
    test_labels,
    test_predictions,
    zero_division=0,
)


f1 = f1_score(
    test_labels,
    test_predictions,
    zero_division=0,
)


auc = roc_auc_score(
    test_labels,
    test_probabilities,
)


cm = confusion_matrix(
    test_labels,
    test_predictions,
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
# PRINT TEST RESULTS
# ============================================================

print()

print(
    f"Threshold used:         "
    f"{best_threshold:.2f}"
)

print()

print(
    f"Accuracy:               "
    f"{accuracy:.4f}"
)

print(
    f"Balanced accuracy:      "
    f"{balanced_accuracy:.4f}"
)

print(
    f"Precision (wet):        "
    f"{precision:.4f}"
)

print(
    f"Recall (wet):           "
    f"{recall:.4f}"
)

print(
    f"Specificity (dry):      "
    f"{specificity:.4f}"
)

print(
    f"F1 (wet):               "
    f"{f1:.4f}"
)

print(
    f"ROC-AUC:                "
    f"{auc:.4f}"
)


print()
print("Confusion matrix:")
print()

print(cm)

print()
print("Rows = actual")
print("Columns = predicted")

print()
print(
    "             Pred Dry   Pred Wet"
)

print(
    f"Actual Dry   "
    f"{cm[0, 0]:9d}   "
    f"{cm[0, 1]:9d}"
)

print(
    f"Actual Wet   "
    f"{cm[1, 0]:9d}   "
    f"{cm[1, 1]:9d}"
)


# ============================================================
# SAVE THRESHOLD RESULTS
# ============================================================

OUTPUT_FILE = Path(
    r".\results\threshold_analysis.csv"
)

results_df.to_csv(
    OUTPUT_FILE,
    index=False,
)


print()
print(
    f"Threshold results saved to:"
)

print(
    OUTPUT_FILE
)


print()
print("=" * 70)
print("THRESHOLD ANALYSIS COMPLETE")
print("=" * 70)