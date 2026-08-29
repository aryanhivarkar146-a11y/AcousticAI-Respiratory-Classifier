from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
)

from option_b_dataset import build_datasets
from recover_v5_thresholds import V5Model


# ============================================================
# CONFIG
# ============================================================

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

CHECKPOINT_PATH = "results/option_b/checkpoints/option_b_v5_best.pt"

BATCH_SIZE = 32

CLASS_NAMES = [
    "normal",
    "wheeze",
    "crackle",
    "wheeze_crackle",
]


# ============================================================
# HEADER
# ============================================================

print("=" * 70)
print("ICBHI TEST EVALUATION")
print("=" * 70)

print()
print(f"Device: {DEVICE}")
print(f"Checkpoint: {CHECKPOINT_PATH}")


# ============================================================
# CHECK CHECKPOINT
# ============================================================

if not Path(CHECKPOINT_PATH).exists():

    raise FileNotFoundError(
        f"Checkpoint not found:\n{CHECKPOINT_PATH}"
    )


# ============================================================
# LOAD ICBHI TEST DATASET
# ============================================================

print()
print("=" * 70)
print("LOADING ICBHI TEST DATA")
print("=" * 70)

icbhi_test, _ = build_datasets(
    split="test"
)

print()
print(
    f"ICBHI test samples: "
    f"{len(icbhi_test):,}"
)


# ============================================================
# TEST LABEL DISTRIBUTION
# ============================================================

test_labels = []

for index in range(
    len(icbhi_test)
):

    sample = icbhi_test[index]

    test_labels.append(
        int(
            sample["label"]
        )
    )


print()
print("Test label distribution:")

label_counts = pd.Series(
    test_labels
).value_counts().sort_index()


for class_id, count in label_counts.items():

    print(
        f"  {CLASS_NAMES[class_id]:<18}"
        f"{count}"
    )


# ============================================================
# DATALOADER
# ============================================================

loader = DataLoader(
    icbhi_test,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0,
    pin_memory=(
        DEVICE.type == "cuda"
    ),
)


# ============================================================
# LOAD MODEL
# ============================================================

print()
print("=" * 70)
print("LOADING MODEL")
print("=" * 70)


model = V5Model()

checkpoint = torch.load(
    CHECKPOINT_PATH,
    map_location=DEVICE,
    weights_only=False
)


if (
    isinstance(checkpoint, dict)
    and "model_state_dict" in checkpoint
):

    model.load_state_dict(
        checkpoint[
            "model_state_dict"
        ]
    )

    print()
    print(
        f"Checkpoint epoch: "
        f"{checkpoint.get('epoch', 'unknown')}"
    )

    print(
        f"Best validation score: "
        f"{checkpoint.get('best_validation_score', 'unknown')}"
    )

else:

    model.load_state_dict(
        checkpoint
    )


model = model.to(
    DEVICE
)

model.eval()


# ============================================================
# INFERENCE
# ============================================================

print()
print("=" * 70)
print("RUNNING TEST INFERENCE")
print("=" * 70)


all_labels = []
all_predictions = []


with torch.no_grad():

    for batch in loader:

        x = batch[
            "x"
        ].to(
            DEVICE,
            non_blocking=True,
        )

        labels = batch[
            "label"
        ].to(
            DEVICE,
            non_blocking=True,
        )


        logits = model(x)


        predictions = torch.argmax(
            logits,
            dim=1,
        )


        all_labels.extend(
            labels.cpu()
            .numpy()
            .tolist()
        )

        all_predictions.extend(
            predictions.cpu()
            .numpy()
            .tolist()
        )


y_true = np.asarray(
    all_labels
)

y_pred = np.asarray(
    all_predictions
)


print()
print(
    f"Predictions generated: "
    f"{len(y_pred):,}"
)


# ============================================================
# CLASSIFICATION REPORT
# ============================================================

print()
print("=" * 70)
print("ICBHI CLASSIFICATION REPORT")
print("=" * 70)

report = classification_report(
    y_true,
    y_pred,
    labels=[
        0,
        1,
        2,
        3,
    ],
    target_names=CLASS_NAMES,
    digits=4,
    zero_division=0,
)

print()
print(report)


# ============================================================
# CONFUSION MATRIX
# ============================================================

cm = confusion_matrix(
    y_true,
    y_pred,
    labels=[
        0,
        1,
        2,
        3,
    ],
)


print()
print("=" * 70)
print("CONFUSION MATRIX")
print("=" * 70)

print()
print(
    "Rows    = actual class"
)

print(
    "Columns = predicted class"
)

print()

print(
    pd.DataFrame(
        cm,
        index=CLASS_NAMES,
        columns=CLASS_NAMES,
    )
)


# ============================================================
# NORMALIZED CONFUSION MATRIX
# ============================================================

row_totals = cm.sum(
    axis=1,
    keepdims=True,
)

normalized_cm = np.divide(
    cm.astype(float),
    row_totals,
    out=np.zeros_like(
        cm,
        dtype=float,
    ),
    where=row_totals != 0,
)


print()
print("=" * 70)
print("NORMALIZED CONFUSION MATRIX")
print("=" * 70)

print()

print(
    pd.DataFrame(
        np.round(
            normalized_cm,
            4,
        ),
        index=CLASS_NAMES,
        columns=CLASS_NAMES,
    )
)


# ============================================================
# MANUAL METRICS
# ============================================================

print()
print("=" * 70)
print("PER-CLASS RECALL")
print("=" * 70)

for i, class_name in enumerate(
    CLASS_NAMES
):

    total_actual = cm[
        i
    ].sum()

    correct = cm[
        i,
        i
    ]

    recall = (
        correct / total_actual
        if total_actual > 0
        else 0.0
    )

    print(
        f"{class_name:<18}"
        f"{recall:.4f}"
    )


# ============================================================
# SAVE RESULTS
# ============================================================

OUTPUT_DIR = Path(
    r"results\option_b\evaluation"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)


# ------------------------------------------------------------
# Confusion matrix CSV
# ------------------------------------------------------------

cm_csv = (
    OUTPUT_DIR
    / "icbhi_confusion_matrix.csv"
)

pd.DataFrame(
    cm,
    index=CLASS_NAMES,
    columns=CLASS_NAMES,
).to_csv(
    cm_csv
)


# ------------------------------------------------------------
# Classification report CSV
# ------------------------------------------------------------

report_dict = classification_report(
    y_true,
    y_pred,
    labels=[
        0,
        1,
        2,
        3,
    ],
    target_names=CLASS_NAMES,
    output_dict=True,
    zero_division=0,
)

report_csv = (
    OUTPUT_DIR
    / "icbhi_classification_report.csv"
)

pd.DataFrame(
    report_dict
).transpose().to_csv(
    report_csv
)


# ============================================================
# CONFUSION MATRIX IMAGE
# ============================================================

import matplotlib.pyplot as plt


display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=CLASS_NAMES,
)

display.plot(
    xticks_rotation=45
)

plt.title(
    "ICBHI Test Confusion Matrix"
)

plt.tight_layout()


cm_png = (
    OUTPUT_DIR
    / "icbhi_confusion_matrix.png"
)

plt.savefig(
    cm_png,
    dpi=200,
    bbox_inches="tight",
)

plt.close()


# ============================================================
# COMPLETE
# ============================================================

print()
print("=" * 70)
print("ICBHI EVALUATION COMPLETE")
print("=" * 70)

print()
print(
    f"Confusion matrix CSV:"
)

print(
    cm_csv
)

print()
print(
    f"Classification report CSV:"
)

print(
    report_csv
)

print()
print(
    f"Confusion matrix image:"
)

print(
    cm_png
)

print()
print("=" * 70)