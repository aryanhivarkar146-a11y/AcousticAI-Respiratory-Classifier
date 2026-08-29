from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader


# ============================================================
# ICBHI V5 PARTICIPANT-LEVEL FAILURE ANALYSIS
#
# PURPOSE
#
# Analyze the existing V5 checkpoint on the existing ICBHI
# TEST SET, participant by participant.
#
# THIS SCRIPT DOES NOT:
#   - train
#   - tune thresholds
#   - modify checkpoints
#   - use validation data
#
# It only performs diagnostic test-set analysis.
#
# V5:
#   Original 4-class ICBHI classifier
#
# Classes:
#   0 = normal
#   1 = wheeze
#   2 = crackle
#   3 = wheeze_crackle
# ============================================================


# ============================================================
# CONFIGURATION
# ============================================================

BATCH_SIZE = 32

NUM_WORKERS = 0

DEVICE = torch.device(
    "cuda"
    if torch.cuda.is_available()
    else "cpu"
)


# ============================================================
# PATHS
# ============================================================

PROJECT_ROOT = Path(
    r"C:\Offline Edge-AI Acoustic model"
)

V5_CHECKPOINT = (
    PROJECT_ROOT
    / "results"
    / "option_b"
    / "checkpoints"
    / "option_b_v5_best.pt"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "results"
    / "option_b"
    / "evaluation"
    / "v5_participant_analysis"
)

PARTICIPANT_CSV = (
    OUTPUT_DIR
    / "v5_participant_metrics.csv"
)

CLASS_SUMMARY_CSV = (
    OUTPUT_DIR
    / "v5_class_summary.csv"
)

RECORD_CSV = (
    OUTPUT_DIR
    / "v5_record_level_predictions.csv"
)


# ============================================================
# CLASS NAMES
# ============================================================

CLASS_NAMES = [
    "normal",
    "wheeze",
    "crackle",
    "wheeze_crackle",
]

NUM_CLASSES = 4


# ============================================================
# V5 MODEL
#
# This is deliberately NOT imported from the current
# option_b_model.py because your current file contains the
# newer V8 dual-attribute architecture.
#
# V5 used the original 4-class ICBHI head.
# ============================================================

class ConvBlock(nn.Module):

    def __init__(
        self,
        in_channels,
        out_channels,
        stride=1,
    ):

        super().__init__()

        self.block = nn.Sequential(

            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size=3,
                stride=stride,
                padding=1,
                bias=False,
            ),

            nn.BatchNorm2d(
                out_channels
            ),

            nn.ReLU(
                inplace=True
            ),
        )

    def forward(self, x):

        return self.block(x)


class V5AcousticBackbone(nn.Module):

    def __init__(self):

        super().__init__()

        self.features = nn.Sequential(

            ConvBlock(
                1,
                16,
                stride=2,
            ),

            ConvBlock(
                16,
                32,
                stride=2,
            ),

            ConvBlock(
                32,
                64,
                stride=2,
            ),

            ConvBlock(
                64,
                128,
                stride=2,
            ),

            ConvBlock(
                128,
                192,
                stride=2,
            ),
        )

        self.pool = (
            nn.AdaptiveAvgPool2d(
                (1, 1)
            )
        )

    def forward(self, x):

        x = self.features(x)

        x = self.pool(x)

        x = torch.flatten(
            x,
            start_dim=1,
        )

        return x


class V5Model(nn.Module):

    def __init__(self):

        super().__init__()

        self.backbone = (
            V5AcousticBackbone()
        )

        self.embedding = nn.Sequential(

            nn.Linear(
                192,
                128,
            ),

            nn.ReLU(
                inplace=True
            ),

            nn.Dropout(
                p=0.20
            ),
        )

        # Original ICBHI 4-class head
        self.icbhi_head = nn.Linear(
            128,
            4,
        )

        # Present in the original shared model.
        # It is not used for this analysis, but keeping it here
        # allows the full checkpoint to load correctly.
        self.coswara_head = nn.Linear(
            128,
            2,
        )

    def forward(self, x):

        features = (
            self.backbone(x)
        )

        embedding = (
            self.embedding(features)
        )

        logits = (
            self.icbhi_head(
                embedding
            )
        )

        return logits


# ============================================================
# METRICS
# ============================================================

def accuracy(
    targets,
    predictions,
):

    targets = np.asarray(
        targets
    )

    predictions = np.asarray(
        predictions
    )

    if len(targets) == 0:

        return 0.0

    return float(
        np.mean(
            targets
            ==
            predictions
        )
    )


def class_metrics(
    targets,
    predictions,
    class_id,
):

    targets = np.asarray(
        targets
    )

    predictions = np.asarray(
        predictions
    )

    tp = np.sum(
        (targets == class_id)
        &
        (predictions == class_id)
    )

    fp = np.sum(
        (targets != class_id)
        &
        (predictions == class_id)
    )

    fn = np.sum(
        (targets == class_id)
        &
        (predictions != class_id)
    )

    precision = (
        tp / (tp + fp)
        if (tp + fp) > 0
        else 0.0
    )

    recall = (
        tp / (tp + fn)
        if (tp + fn) > 0
        else 0.0
    )

    if (
        precision + recall
        > 0
    ):

        f1 = (
            2.0
            * precision
            * recall
            /
            (
                precision
                +
                recall
            )
        )

    else:

        f1 = 0.0

    return (
        float(precision),
        float(recall),
        float(f1),
    )


def macro_f1(
    targets,
    predictions,
):

    scores = []

    for class_id in range(
        NUM_CLASSES
    ):

        _, _, f1 = (
            class_metrics(
                targets,
                predictions,
                class_id,
            )
        )

        scores.append(
            f1
        )

    return float(
        np.mean(scores)
    )


# ============================================================
# LOAD ICBHI TEST DATA
#
# Uses the CURRENT option_b_dataset.py interface:
#
#     build_datasets(split="test")
#
# No normalize argument.
# ============================================================

def load_test_dataset():

    print()
    print(
        "=" * 70
    )

    print(
        "LOADING ICBHI V5 TEST DATA"
    )

    print(
        "=" * 70
    )

    from option_b_dataset import (
        build_datasets
    )

    icbhi_test, _ = (
        build_datasets(
            split="test"
        )
    )

    print()
    print(
        f"ICBHI test samples: "
        f"{len(icbhi_test):,}"
    )

    return icbhi_test


# ============================================================
# LOAD V5 CHECKPOINT
# ============================================================

def load_v5_model():

    print()
    print(
        "=" * 70
    )

    print(
        "LOADING V5 CHECKPOINT"
    )

    print(
        "=" * 70
    )

    if not V5_CHECKPOINT.exists():

        raise FileNotFoundError(
            "V5 checkpoint not found:\n"
            f"{V5_CHECKPOINT}"
        )

    print()
    print(
        "Checkpoint:"
    )

    print(
        V5_CHECKPOINT
    )

    model = (
        V5Model()
        .to(DEVICE)
    )

    checkpoint = torch.load(
        V5_CHECKPOINT,
        map_location=DEVICE,
        weights_only=False,
    )

    if (
        not isinstance(
            checkpoint,
            dict,
        )
        or
        "model_state_dict"
        not in checkpoint
    ):

        raise ValueError(
            "Unexpected V5 checkpoint format."
        )

    model.load_state_dict(
        checkpoint[
            "model_state_dict"
        ],
        strict=True,
    )

    model.eval()

    print()
    print(
        "✓ V5 model loaded successfully"
    )

    if "epoch" in checkpoint:

        print(
            f"Checkpoint epoch: "
            f"{checkpoint['epoch']}"
        )

    if (
        "best_validation_score"
        in checkpoint
    ):

        print(
            "Best validation score: "
            f"{checkpoint['best_validation_score']}"
        )

    print(
        "Parameter count: "
        f"{sum(p.numel() for p in model.parameters()):,}"
    )

    return model


# ============================================================
# RUN INFERENCE
# ============================================================

@torch.no_grad()
def run_inference(
    model,
    dataset,
):

    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=(
            DEVICE.type == "cuda"
        ),
    )

    all_targets = []

    all_predictions = []

    all_probabilities = []

    all_participants = []

    all_indices = []

    for batch in loader:

        x = batch[
            "x"
        ].to(
            DEVICE,
            non_blocking=True,
        )

        labels = (
            batch[
                "label"
            ]
            .cpu()
            .numpy()
        )

        logits = model(x)

        probabilities = (
            torch.softmax(
                logits,
                dim=1,
            )
            .cpu()
            .numpy()
        )

        predictions = np.argmax(
            probabilities,
            axis=1,
        )

        participants = batch[
            "participant_id"
        ]

        if torch.is_tensor(
            participants
        ):

            participants = (
                participants
                .cpu()
                .numpy()
                .tolist()
            )

        else:

            participants = list(
                participants
            )

        indices = batch[
            "index"
        ]

        if torch.is_tensor(
            indices
        ):

            indices = (
                indices
                .cpu()
                .numpy()
                .tolist()
            )

        else:

            indices = list(
                indices
            )

        all_targets.extend(
            labels.tolist()
        )

        all_predictions.extend(
            predictions.tolist()
        )

        all_probabilities.extend(
            probabilities.tolist()
        )

        all_participants.extend(
            [
                str(x)
                for x in participants
            ]
        )

        all_indices.extend(
            [
                int(x)
                for x in indices
            ]
        )

    return (
        np.asarray(
            all_targets,
            dtype=np.int64,
        ),
        np.asarray(
            all_predictions,
            dtype=np.int64,
        ),
        np.asarray(
            all_probabilities,
            dtype=np.float32,
        ),
        np.asarray(
            all_participants
        ),
        np.asarray(
            all_indices,
            dtype=np.int64,
        ),
    )


# ============================================================
# PARTICIPANT ANALYSIS
# ============================================================

def analyze_participants(
    targets,
    predictions,
    probabilities,
    participants,
):

    rows = []

    unique_participants = sorted(
        np.unique(
            participants
        ),
        key=str,
    )

    for participant in (
        unique_participants
    ):

        mask = (
            participants
            ==
            participant
        )

        p_targets = targets[
            mask
        ]

        p_predictions = (
            predictions[
                mask
            ]
        )

        p_probabilities = (
            probabilities[
                mask
            ]
        )

        row = {

            "participant_id":
                str(
                    participant
                ),

            "samples":
                int(
                    len(
                        p_targets
                    )
                ),

            "accuracy":
                accuracy(
                    p_targets,
                    p_predictions,
                ),

            "macro_f1":
                macro_f1(
                    p_targets,
                    p_predictions,
                ),

            "mean_confidence":
                float(
                    np.mean(
                        np.max(
                            p_probabilities,
                            axis=1,
                        )
                    )
                ),
        }

        for class_id, class_name in (
            enumerate(
                CLASS_NAMES
            )
        ):

            support = int(
                np.sum(
                    p_targets
                    ==
                    class_id
                )
            )

            predicted = int(
                np.sum(
                    p_predictions
                    ==
                    class_id
                )
            )

            _, recall, f1 = (
                class_metrics(
                    p_targets,
                    p_predictions,
                    class_id,
                )
            )

            row[
                f"{class_name}_support"
            ] = support

            row[
                f"{class_name}_predicted"
            ] = predicted

            row[
                f"{class_name}_recall"
            ] = recall

            row[
                f"{class_name}_f1"
            ] = f1

        rows.append(
            row
        )

    return pd.DataFrame(
        rows
    )


# ============================================================
# GLOBAL CLASS SUMMARY
# ============================================================

def make_class_summary(
    targets,
    predictions,
):

    rows = []

    for class_id, class_name in (
        enumerate(
            CLASS_NAMES
        )
    ):

        precision, recall, f1 = (
            class_metrics(
                targets,
                predictions,
                class_id,
            )
        )

        rows.append(
            {
                "class":
                    class_name,

                "support":
                    int(
                        np.sum(
                            targets
                            ==
                            class_id
                        )
                    ),

                "predicted":
                    int(
                        np.sum(
                            predictions
                            ==
                            class_id
                        )
                    ),

                "precision":
                    precision,

                "recall":
                    recall,

                "f1":
                    f1,
            }
        )

    return pd.DataFrame(
        rows
    )


# ============================================================
# RECORD-LEVEL RESULTS
# ============================================================

def make_record_dataframe(
    targets,
    predictions,
    probabilities,
    participants,
    indices,
):

    rows = []

    for i in range(
        len(targets)
    ):

        actual = int(
            targets[i]
        )

        predicted = int(
            predictions[i]
        )

        row = {

            "dataset_index":
                int(
                    indices[i]
                ),

            "participant_id":
                str(
                    participants[i]
                ),

            "actual_class":
                actual,

            "actual_label":
                CLASS_NAMES[
                    actual
                ],

            "predicted_class":
                predicted,

            "predicted_label":
                CLASS_NAMES[
                    predicted
                ],

            "correct":
                bool(
                    actual
                    ==
                    predicted
                ),

            "confidence":
                float(
                    np.max(
                        probabilities[i]
                    )
                ),
        }

        for class_id, class_name in (
            enumerate(
                CLASS_NAMES
            )
        ):

            row[
                f"prob_{class_name}"
            ] = float(
                probabilities[
                    i,
                    class_id
                ]
            )

        rows.append(
            row
        )

    return pd.DataFrame(
        rows
    )


# ============================================================
# GLOBAL REPORT
# ============================================================

def print_global_report(
    targets,
    predictions,
):

    print()
    print(
        "=" * 70
    )

    print(
        "GLOBAL V5 TEST RESULT"
    )

    print(
        "=" * 70
    )

    print(
        f"Samples: "
        f"{len(targets):,}"
    )

    print(
        f"Accuracy: "
        f"{accuracy(targets, predictions):.4f}"
    )

    print(
        f"Macro-F1: "
        f"{macro_f1(targets, predictions):.4f}"
    )

    print()
    print(
        "GLOBAL PER-CLASS METRICS"
    )

    for class_id, class_name in (
        enumerate(
            CLASS_NAMES
        )
    ):

        precision, recall, f1 = (
            class_metrics(
                targets,
                predictions,
                class_id,
            )
        )

        support = int(
            np.sum(
                targets
                ==
                class_id
            )
        )

        predicted = int(
            np.sum(
                predictions
                ==
                class_id
            )
        )

        print(
            f"  {class_name:<18}"
            f"support={support:<4}"
            f"predicted={predicted:<4}"
            f"precision={precision:.4f}"
            f"recall={recall:.4f}"
            f"F1={f1:.4f}"
        )


# ============================================================
# PARTICIPANT REPORT
# ============================================================

def print_participant_report(
    participant_df,
):

    print()
    print(
        "=" * 70
    )

    print(
        "PARTICIPANT-LEVEL RESULTS"
    )

    print(
        "=" * 70
    )

    columns = [
        "participant_id",
        "samples",
        "accuracy",
        "macro_f1",
        "normal_recall",
        "wheeze_recall",
        "crackle_recall",
        "wheeze_crackle_recall",
        "mean_confidence",
    ]

    display_df = (
        participant_df[
            columns
        ]
        .sort_values(
            "macro_f1"
        )
    )

    print(
        display_df.to_string(
            index=False,
            float_format=lambda x:
            f"{x:.4f}",
        )
    )

    print()
    print(
        "HARDEST 5 PARTICIPANTS"
    )

    hardest = (
        participant_df
        .sort_values(
            "macro_f1"
        )
        .head(5)
    )

    for _, row in (
        hardest.iterrows()
    ):

        print(
            f"  Participant "
            f"{row['participant_id']}: "
            f"Macro-F1="
            f"{row['macro_f1']:.4f}, "
            f"samples="
            f"{int(row['samples'])}"
        )

    print()
    print(
        "BEST 5 PARTICIPANTS"
    )

    best = (
        participant_df
        .sort_values(
            "macro_f1",
            ascending=False,
        )
        .head(5)
    )

    for _, row in (
        best.iterrows()
    ):

        print(
            f"  Participant "
            f"{row['participant_id']}: "
            f"Macro-F1="
            f"{row['macro_f1']:.4f}, "
            f"samples="
            f"{int(row['samples'])}"
        )


# ============================================================
# PREDICTION BIAS
# ============================================================

def print_prediction_bias(
    participant_df,
):

    print()
    print(
        "=" * 70
    )

    print(
        "NORMAL-PREDICTION BIAS"
    )

    print(
        "=" * 70
    )

    rows = (
        participant_df
        .copy()
    )

    rows[
        "normal_prediction_rate"
    ] = (
        rows[
            "normal_predicted"
        ]
        /
        rows["samples"]
    )

    rows = rows.sort_values(
        "normal_prediction_rate",
        ascending=False,
    )

    for _, row in rows.iterrows():

        print(
            f"  Participant "
            f"{row['participant_id']}: "
            f"normal_pred_rate="
            f"{row['normal_prediction_rate']:.3f}"
        )


# ============================================================
# MAIN
# ============================================================

def main():

    print()
    print(
        "=" * 70
    )

    print(
        "ICBHI V5 PARTICIPANT-LEVEL FAILURE ANALYSIS"
    )

    print(
        "=" * 70
    )

    print()
    print(
        f"Device: {DEVICE}"
    )

    if DEVICE.type == "cuda":

        print(
            f"GPU: "
            f"{torch.cuda.get_device_name(0)}"
        )

    # --------------------------------------------------------
    # Output directory
    # --------------------------------------------------------

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    # --------------------------------------------------------
    # Test dataset
    # --------------------------------------------------------

    test_dataset = (
        load_test_dataset()
    )

    # --------------------------------------------------------
    # V5 model
    # --------------------------------------------------------

    model = (
        load_v5_model()
    )

    # --------------------------------------------------------
    # Inference
    # --------------------------------------------------------

    print()
    print(
        "=" * 70
    )

    print(
        "RUNNING V5 TEST INFERENCE"
    )

    print(
        "=" * 70
    )

    (
        targets,
        predictions,
        probabilities,
        participants,
        indices,
    ) = run_inference(
        model,
        test_dataset,
    )

    print()
    print(
        f"Predictions generated: "
        f"{len(predictions):,}"
    )

    # --------------------------------------------------------
    # Global
    # --------------------------------------------------------

    print_global_report(
        targets,
        predictions,
    )

    # --------------------------------------------------------
    # Participant analysis
    # --------------------------------------------------------

    participant_df = (
        analyze_participants(
            targets,
            predictions,
            probabilities,
            participants,
        )
    )

    print_participant_report(
        participant_df
    )

    print_prediction_bias(
        participant_df
    )

    # --------------------------------------------------------
    # Class summary
    # --------------------------------------------------------

    class_summary_df = (
        make_class_summary(
            targets,
            predictions,
        )
    )

    # --------------------------------------------------------
    # Record-level
    # --------------------------------------------------------

    record_df = (
        make_record_dataframe(
            targets,
            predictions,
            probabilities,
            participants,
            indices,
        )
    )

    # --------------------------------------------------------
    # Save
    # --------------------------------------------------------

    participant_df.to_csv(
        PARTICIPANT_CSV,
        index=False,
    )

    class_summary_df.to_csv(
        CLASS_SUMMARY_CSV,
        index=False,
    )

    record_df.to_csv(
        RECORD_CSV,
        index=False,
    )

    # --------------------------------------------------------
    # Final
    # --------------------------------------------------------

    print()
    print(
        "=" * 70
    )

    print(
        "ANALYSIS FILES SAVED"
    )

    print(
        "=" * 70
    )

    print()
    print(
        "Participant metrics:"
    )

    print(
        PARTICIPANT_CSV
    )

    print()
    print(
        "Class summary:"
    )

    print(
        CLASS_SUMMARY_CSV
    )

    print()
    print(
        "Record-level predictions:"
    )

    print(
        RECORD_CSV
    )

    print()
    print(
        "=" * 70
    )

    print(
        "V5 PARTICIPANT ANALYSIS COMPLETE"
    )

    print(
        "=" * 70
    )


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":

    main()