from pathlib import Path
import random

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

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# ============================================================
# CONFIGURATION
# ============================================================

MANIFEST = Path(
    r".\results\stage3_final_split.csv"
)

OUTPUT_DIR = Path(
    r".\results\stage3_model"
)

MODEL_PATH = OUTPUT_DIR / "best_cough_cnn.pt"

N_MELS = 128
TARGET_FRAMES = 256

BATCH_SIZE = 16

EPOCHS = 40

LEARNING_RATE = 0.0005

WEIGHT_DECAY = 1e-4

DROPOUT = 0.35

PATIENCE = 7

RANDOM_SEED = 42


# ============================================================
# REPRODUCIBILITY
# ============================================================

random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)
torch.manual_seed(RANDOM_SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(RANDOM_SEED)


# ============================================================
# DEVICE
# ============================================================

DEVICE = torch.device(
    "cuda"
    if torch.cuda.is_available()
    else "cpu"
)

print("=" * 70)
print("STAGE 3.4 / 3.5 — COUGH ACOUSTIC CNN")
print("=" * 70)

print()
print("Device:", DEVICE)

if torch.cuda.is_available():
    print(
        "GPU:",
        torch.cuda.get_device_name(0)
    )


# ============================================================
# OUTPUT DIRECTORY
# ============================================================

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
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


        # ----------------------------------------------------
        # Crop long recordings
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
        # Pad short recordings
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


        # Make fixed size
        mel = self._fix_time_dimension(
            mel
        )


        # ----------------------------------------------------
        # Per-recording normalization
        # ----------------------------------------------------

        mean = mel.mean()
        std = mel.std()

        if std > 1e-6:

            mel = (
                mel - mean
            ) / std

        else:

            mel = mel - mean


        # ----------------------------------------------------
        # Convert:
        #
        # (128, 256)
        #
        # →
        #
        # (1, 128, 256)
        # ----------------------------------------------------

        mel = torch.from_numpy(
            mel
        ).unsqueeze(0)


        label = torch.tensor(
            int(row["label"]),
            dtype=torch.long,
        )


        return mel, label


# ============================================================
# LOAD MANIFEST
# ============================================================

print()
print("Loading dataset manifest...")

df = pd.read_csv(
    MANIFEST
)

print(
    f"Total recordings: {len(df):,}"
)


# ============================================================
# SPLIT DATA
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


print()
print("Dataset sizes:")
print(
    f"Train:       {len(train_df):,}"
)
print(
    f"Validation:  {len(validation_df):,}"
)
print(
    f"Test:        {len(test_df):,}"
)


# ============================================================
# DATASETS
# ============================================================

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
# CNN MODEL
# ============================================================

class CoughCNN(nn.Module):

    def __init__(
        self,
        dropout=DROPOUT,
    ):

        super().__init__()


        self.features = nn.Sequential(

            # ------------------------------------------------
            # Block 1
            # ------------------------------------------------

            nn.Conv2d(
                1,
                16,
                kernel_size=3,
                padding=1,
            ),

            nn.BatchNorm2d(16),

            nn.ReLU(),

            nn.MaxPool2d(2),


            # ------------------------------------------------
            # Block 2
            # ------------------------------------------------

            nn.Conv2d(
                16,
                32,
                kernel_size=3,
                padding=1,
            ),

            nn.BatchNorm2d(32),

            nn.ReLU(),

            nn.MaxPool2d(2),


            # ------------------------------------------------
            # Block 3
            # ------------------------------------------------

            nn.Conv2d(
                32,
                64,
                kernel_size=3,
                padding=1,
            ),

            nn.BatchNorm2d(64),

            nn.ReLU(),

            nn.MaxPool2d(2),


            # ------------------------------------------------
            # Block 4
            # ------------------------------------------------

            nn.Conv2d(
                64,
                128,
                kernel_size=3,
                padding=1,
            ),

            nn.BatchNorm2d(128),

            nn.ReLU(),

        )


        # This removes dependence on the exact
        # spatial dimensions after the convolution blocks.

        self.pool = nn.AdaptiveAvgPool2d(
            (1, 1)
        )


        self.classifier = nn.Sequential(

            nn.Flatten(),

            nn.Dropout(
                dropout
            ),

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
# CREATE MODEL
# ============================================================

model = CoughCNN().to(
    DEVICE
)

print()
print("Model:")
print(model)


# ============================================================
# CLASS WEIGHTS
# ============================================================

# 0 = dry
# 1 = wet

class_counts = (
    train_df["label"]
    .value_counts()
    .sort_index()
)

print()
print("Training class counts:")
print(
    class_counts
)


total = len(train_df)

class_weights = []

for class_index in [0, 1]:

    count = class_counts.get(
        class_index,
        0
    )

    weight = total / (
        2.0 * count
    )

    class_weights.append(
        weight
    )


class_weights = torch.tensor(
    class_weights,
    dtype=torch.float32,
).to(
    DEVICE
)


print()
print(
    "Class weights:"
)

print(
    class_weights.detach()
    .cpu()
    .numpy()
)


# ============================================================
# LOSS
# ============================================================

criterion = nn.CrossEntropyLoss(
    weight=class_weights
)


# ============================================================
# OPTIMIZER
# ============================================================

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=LEARNING_RATE,
    weight_decay=WEIGHT_DECAY,
)


# ============================================================
# LEARNING RATE SCHEDULER
# ============================================================

scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
    optimizer,
    mode="min",
    factor=0.5,
    patience=2,
)


# ============================================================
# METRIC FUNCTION
# ============================================================

def calculate_metrics(
    y_true,
    y_pred,
    y_probability,
):

    accuracy = accuracy_score(
        y_true,
        y_pred
    )

    balanced_accuracy = (
        balanced_accuracy_score(
            y_true,
            y_pred
        )
    )

    precision = precision_score(
        y_true,
        y_pred,
        zero_division=0,
    )

    recall = recall_score(
        y_true,
        y_pred,
        zero_division=0,
    )

    f1 = f1_score(
        y_true,
        y_pred,
        zero_division=0,
    )

    try:

        auc = roc_auc_score(
            y_true,
            y_probability,
        )

    except ValueError:

        auc = float("nan")


    cm = confusion_matrix(
        y_true,
        y_pred,
        labels=[0, 1],
    )


    # Confusion matrix:
    #
    # [[TN, FP],
    #  [FN, TP]]

    tn, fp, fn, tp = cm.ravel()


    if (tn + fp) > 0:

        specificity = (
            tn / (tn + fp)
        )

    else:

        specificity = 0.0


    return {
        "accuracy": accuracy,
        "balanced_accuracy": balanced_accuracy,
        "precision": precision,
        "recall": recall,
        "specificity": specificity,
        "f1": f1,
        "auc": auc,
        "confusion_matrix": cm,
    }


# ============================================================
# TRAIN ONE EPOCH
# ============================================================

def train_one_epoch():

    model.train()

    running_loss = 0.0

    all_labels = []
    all_predictions = []
    all_probabilities = []


    for batch_x, batch_y in train_loader:

        batch_x = batch_x.to(
            DEVICE
        )

        batch_y = batch_y.to(
            DEVICE
        )


        optimizer.zero_grad()


        logits = model(
            batch_x
        )


        loss = criterion(
            logits,
            batch_y
        )


        loss.backward()


        # Prevent unstable large gradients

        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            max_norm=5.0,
        )


        optimizer.step()


        running_loss += (
            loss.item()
            * batch_x.size(0)
        )


        probabilities = torch.softmax(
            logits,
            dim=1,
        )[:, 1]


        predictions = (
            logits.argmax(
                dim=1
            )
        )


        all_labels.extend(
            batch_y.detach()
            .cpu()
            .numpy()
        )

        all_predictions.extend(
            predictions.detach()
            .cpu()
            .numpy()
        )

        all_probabilities.extend(
            probabilities.detach()
            .cpu()
            .numpy()
        )


    epoch_loss = (
        running_loss
        / len(train_dataset)
    )


    metrics = calculate_metrics(
        all_labels,
        all_predictions,
        all_probabilities,
    )


    return epoch_loss, metrics


# ============================================================
# VALIDATION
# ============================================================

@torch.no_grad()
def evaluate(loader, dataset):

    model.eval()

    running_loss = 0.0

    all_labels = []
    all_predictions = []
    all_probabilities = []


    for batch_x, batch_y in loader:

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


        predictions = (
            logits.argmax(
                dim=1
            )
        )


        all_labels.extend(
            batch_y.detach()
            .cpu()
            .numpy()
        )

        all_predictions.extend(
            predictions.detach()
            .cpu()
            .numpy()
        )

        all_probabilities.extend(
            probabilities.detach()
            .cpu()
            .numpy()
        )


    epoch_loss = (
        running_loss
        / len(dataset)
    )


    metrics = calculate_metrics(
        all_labels,
        all_predictions,
        all_probabilities,
    )


    return epoch_loss, metrics


# ============================================================
# TRAINING LOOP
# ============================================================

history = {
    "train_loss": [],
    "validation_loss": [],
    "train_f1": [],
    "validation_f1": [],
    "train_auc": [],
    "validation_auc": [],
    "train_balanced_accuracy": [],
    "validation_balanced_accuracy": [],
}


best_validation_loss = float(
    "inf"
)

epochs_without_improvement = 0


print()
print("=" * 70)
print("STARTING TRAINING")
print("=" * 70)


for epoch in range(
    1,
    EPOCHS + 1
):

    train_loss, train_metrics = (
        train_one_epoch()
    )

    validation_loss, validation_metrics = (
        evaluate(
            validation_loader,
            validation_dataset,
        )
    )


    scheduler.step(
        validation_loss
    )


    history[
        "train_loss"
    ].append(
        train_loss
    )

    history[
        "validation_loss"
    ].append(
        validation_loss
    )

    history[
        "train_f1"
    ].append(
        train_metrics["f1"]
    )

    history[
        "validation_f1"
    ].append(
        validation_metrics["f1"]
    )

    history[
        "train_auc"
    ].append(
        train_metrics["auc"]
    )

    history[
        "validation_auc"
    ].append(
        validation_metrics["auc"]
    )

    history[
        "train_balanced_accuracy"
    ].append(
        train_metrics[
            "balanced_accuracy"
        ]
    )

    history[
        "validation_balanced_accuracy"
    ].append(
        validation_metrics[
            "balanced_accuracy"
        ]
    )


    current_lr = optimizer.param_groups[0][
        "lr"
    ]


    print(
        f"Epoch {epoch:02d}/{EPOCHS} | "
        f"LR={current_lr:.6f} | "
        f"Train Loss={train_loss:.4f} | "
        f"Val Loss={validation_loss:.4f} | "
        f"Train F1={train_metrics['f1']:.3f} | "
        f"Val F1={validation_metrics['f1']:.3f} | "
        f"Val AUC={validation_metrics['auc']:.3f} | "
        f"Val BalAcc={validation_metrics['balanced_accuracy']:.3f}"
    )


    # --------------------------------------------------------
    # SAVE BEST MODEL
    # --------------------------------------------------------

    if validation_loss < best_validation_loss:

        best_validation_loss = (
            validation_loss
        )

        epochs_without_improvement = 0


        checkpoint = {

            "model_state_dict":
                model.state_dict(),

            "model_name":
                "CoughCNN",

            "n_mels":
                N_MELS,

            "target_frames":
                TARGET_FRAMES,

            "classes":
                {
                    0: "dry",
                    1: "wet",
                },

            "class_weights":
                class_weights.detach()
                .cpu(),

            "validation_loss":
                validation_loss,

            "validation_f1":
                validation_metrics["f1"],

            "validation_auc":
                validation_metrics["auc"],

            "random_seed":
                RANDOM_SEED,

        }


        torch.save(
            checkpoint,
            MODEL_PATH,
        )


        print(
            f"  -> Saved best model: "
            f"{MODEL_PATH}"
        )


    else:

        epochs_without_improvement += 1


    # --------------------------------------------------------
    # EARLY STOPPING
    # --------------------------------------------------------

    if (
        epochs_without_improvement
        >= PATIENCE
    ):

        print()
        print(
            "Early stopping triggered."
        )

        break


# ============================================================
# SAVE TRAINING HISTORY
# ============================================================

history_df = pd.DataFrame(
    history
)

history_df.to_csv(
    OUTPUT_DIR / "training_history.csv",
    index=False,
)


# ============================================================
# TRAINING CURVES
# ============================================================

epochs_completed = range(
    1,
    len(
        history["train_loss"]
    ) + 1,
)


plt.figure(
    figsize=(8, 5)
)

plt.plot(
    epochs_completed,
    history["train_loss"],
    label="Train loss",
)

plt.plot(
    epochs_completed,
    history["validation_loss"],
    label="Validation loss",
)

plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("Cough CNN — Loss")

plt.legend()

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "loss_curve.png",
    dpi=150,
)

plt.close()


plt.figure(
    figsize=(8, 5)
)

plt.plot(
    epochs_completed,
    history["train_f1"],
    label="Train F1",
)

plt.plot(
    epochs_completed,
    history["validation_f1"],
    label="Validation F1",
)

plt.xlabel("Epoch")
plt.ylabel("F1")

plt.title(
    "Cough CNN — F1 Score"
)

plt.legend()

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "f1_curve.png",
    dpi=150,
)

plt.close()


# ============================================================
# LOAD BEST MODEL
# ============================================================

print()
print("=" * 70)
print("LOADING BEST MODEL")
print("=" * 70)

checkpoint = torch.load(
    MODEL_PATH,
    map_location=DEVICE,
)

model.load_state_dict(
    checkpoint[
        "model_state_dict"
    ]
)

model.to(
    DEVICE
)


# ============================================================
# FINAL TEST EVALUATION
# ============================================================

print()
print("=" * 70)
print("FINAL TEST EVALUATION")
print("=" * 70)


test_loss, test_metrics = evaluate(
    test_loader,
    test_dataset,
)


print()
print(
    f"Test loss:              "
    f"{test_loss:.4f}"
)

print(
    f"Accuracy:               "
    f"{test_metrics['accuracy']:.4f}"
)

print(
    f"Balanced accuracy:      "
    f"{test_metrics['balanced_accuracy']:.4f}"
)

print(
    f"Precision (wet):        "
    f"{test_metrics['precision']:.4f}"
)

print(
    f"Recall (wet):           "
    f"{test_metrics['recall']:.4f}"
)

print(
    f"Specificity (dry):      "
    f"{test_metrics['specificity']:.4f}"
)

print(
    f"F1 (wet):               "
    f"{test_metrics['f1']:.4f}"
)

print(
    f"ROC-AUC:                "
    f"{test_metrics['auc']:.4f}"
)


# ============================================================
# CONFUSION MATRIX
# ============================================================

cm = test_metrics[
    "confusion_matrix"
]

print()
print(
    "Confusion matrix:"
)

print(cm)

print()
print(
    "Rows = actual"
)

print(
    "Columns = predicted"
)

print()
print(
    "             Pred Dry   Pred Wet"
)

print(
    f"Actual Dry   {cm[0, 0]:9d}   {cm[0, 1]:9d}"
)

print(
    f"Actual Wet   {cm[1, 0]:9d}   {cm[1, 1]:9d}"
)


plt.figure(
    figsize=(6, 5)
)

plt.imshow(
    cm
)

plt.title(
    "Dry vs Wet Cough — Test Confusion Matrix"
)

plt.xlabel(
    "Predicted"
)

plt.ylabel(
    "Actual"
)

plt.xticks(
    [0, 1],
    ["Dry", "Wet"]
)

plt.yticks(
    [0, 1],
    ["Dry", "Wet"]
)


for i in range(2):

    for j in range(2):

        plt.text(
            j,
            i,
            str(cm[i, j]),
            ha="center",
            va="center",
        )


plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "confusion_matrix.png",
    dpi=150,
)

plt.close()


# ============================================================
# FINAL SUMMARY
# ============================================================

print()
print("=" * 70)
print("STAGE 3.5 COMPLETE")
print("=" * 70)

print()
print(
    "Best model:"
)

print(
    MODEL_PATH
)

print()
print(
    "Training history:"
)

print(
    OUTPUT_DIR
    / "training_history.csv"
)

print()
print(
    "Training curves:"
)

print(
    OUTPUT_DIR
    / "loss_curve.png"
)

print(
    OUTPUT_DIR
    / "f1_curve.png"
)

print()
print(
    "Confusion matrix:"
)

print(
    OUTPUT_DIR
    / "confusion_matrix.png"
)

print()
print(
    "Classes:"
)

print(
    "0 = dry"
)

print(
    "1 = wet"
)