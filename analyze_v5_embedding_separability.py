from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader


# ============================================================
# V5 EMBEDDING SEPARABILITY ANALYSIS
#
# PURPOSE
#
# Determine whether the V5 learned 128-D embedding separates:
#
#   normal
#   wheeze
#   crackle
#   wheeze_crackle
#
# We perform:
#
#   1. Embedding extraction
#   2. Class centroid calculation
#   3. Nearest-centroid classification
#   4. Train/validation/test Macro-F1
#   5. Within-class / between-class distances
#   6. Per-class embedding statistics
#
# NO TRAINING
# NO CHECKPOINT MODIFICATION
# NO THRESHOLD TUNING
#
# The nearest-centroid classifier is fitted ONLY on the
# training embeddings.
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
    / "v5_embedding_analysis"
)

EMBEDDING_CSV = (
    OUTPUT_DIR
    / "v5_embeddings.csv"
)

CLASS_STATS_CSV = (
    OUTPUT_DIR
    / "v5_embedding_class_stats.csv"
)

CENTROID_CSV = (
    OUTPUT_DIR
    / "v5_embedding_centroids.csv"
)

DISTANCE_CSV = (
    OUTPUT_DIR
    / "v5_embedding_class_distances.csv"
)

RESULTS_CSV = (
    OUTPUT_DIR
    / "v5_embedding_separability_results.csv"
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

EMBEDDING_DIM = 128


# ============================================================
# V5 MODEL ARCHITECTURE
#
# Kept locally so this analysis does not depend on the current
# V8/V9 option_b_model.py architecture.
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

        self.icbhi_head = nn.Linear(
            128,
            4,
        )

        self.coswara_head = nn.Linear(
            128,
            2,
        )

    def extract_embedding(
        self,
        x,
    ):

        features = (
            self.backbone(x)
        )

        embedding = (
            self.embedding(
                features
            )
        )

        return embedding

    def forward(self, x):

        embedding = (
            self.extract_embedding(
                x
            )
        )

        return self.icbhi_head(
            embedding
        )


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


def class_f1(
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
        if tp + fp > 0
        else 0.0
    )

    recall = (
        tp / (tp + fn)
        if tp + fn > 0
        else 0.0
    )

    if precision + recall > 0:

        return float(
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

    return 0.0


def macro_f1(
    targets,
    predictions,
):

    scores = []

    for class_id in range(
        NUM_CLASSES
    ):

        scores.append(
            class_f1(
                targets,
                predictions,
                class_id,
            )
        )

    return float(
        np.mean(scores)
    )


# ============================================================
# LOAD DATA
# ============================================================

def load_dataset(
    split,
):

    from option_b_dataset import (
        build_datasets
    )

    icbhi_dataset, _ = (
        build_datasets(
            split=split
        )
    )

    return icbhi_dataset


# ============================================================
# LOAD V5 MODEL
# ============================================================

def load_model():

    print()
    print(
        "=" * 70
    )

    print(
        "LOADING V5 MODEL"
    )

    print(
        "=" * 70
    )

    if not V5_CHECKPOINT.exists():

        raise FileNotFoundError(
            "V5 checkpoint not found:\n"
            f"{V5_CHECKPOINT}"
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

    parameter_count = sum(
        parameter.numel()
        for parameter
        in model.parameters()
    )

    print()
    print(
        "✓ V5 model loaded"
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
        f"Parameters: "
        f"{parameter_count:,}"
    )

    return model


# ============================================================
# EXTRACT EMBEDDINGS
# ============================================================

@torch.no_grad()
def extract_embeddings(
    model,
    dataset,
    split,
):

    print()
    print(
        "=" * 70
    )

    print(
        f"EXTRACTING {split.upper()} EMBEDDINGS"
    )

    print(
        "=" * 70
    )

    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=(
            DEVICE.type == "cuda"
        ),
    )

    all_embeddings = []

    all_labels = []

    all_participants = []

    all_indices = []

    total = len(dataset)

    processed = 0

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

        embeddings = (
            model.extract_embedding(
                x
            )
        )

        embeddings = (
            embeddings
            .cpu()
            .numpy()
            .astype(
                np.float32
            )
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

        all_embeddings.append(
            embeddings
        )

        all_labels.extend(
            labels.tolist()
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

        processed += len(
            labels
        )

        if (
            processed % 1000 == 0
            or
            processed == total
        ):

            print(
                f"[{processed:,}/{total:,}] "
                "processed"
            )

    embeddings = np.concatenate(
        all_embeddings,
        axis=0,
    )

    labels = np.asarray(
        all_labels,
        dtype=np.int64,
    )

    participants = np.asarray(
        all_participants
    )

    indices = np.asarray(
        all_indices,
        dtype=np.int64,
    )

    if embeddings.shape[1] != (
        EMBEDDING_DIM
    ):

        raise ValueError(
            "Unexpected embedding "
            f"dimension: "
            f"{embeddings.shape}"
        )

    print()
    print(
        f"{split.upper()} embeddings: "
        f"{embeddings.shape}"
    )

    return (
        embeddings,
        labels,
        participants,
        indices,
    )


# ============================================================
# CLASS CENTROIDS
# ============================================================

def calculate_centroids(
    embeddings,
    labels,
):

    centroids = {}

    for class_id in range(
        NUM_CLASSES
    ):

        mask = (
            labels
            ==
            class_id
        )

        if not np.any(mask):

            raise ValueError(
                f"No samples for class "
                f"{class_id}"
            )

        centroid = np.mean(
            embeddings[
                mask
            ],
            axis=0,
        )

        centroids[
            class_id
        ] = centroid

    return centroids


# ============================================================
# EUCLIDEAN DISTANCE
# ============================================================

def distances_to_centroids(
    embeddings,
    centroids,
):

    centroid_matrix = np.vstack(
        [
            centroids[
                class_id
            ]
            for class_id in range(
                NUM_CLASSES
            )
        ]
    )

    # Shape:
    #
    # embeddings:
    #   N × 128
    #
    # centroids:
    #   4 × 128
    #
    # distances:
    #   N × 4

    distances = (
        np.sum(
            (
                embeddings[
                    :,
                    None,
                    :
                ]
                -
                centroid_matrix[
                    None,
                    :,
                    :
                ]
            )
            ** 2,
            axis=2,
        )
    )

    distances = np.sqrt(
        distances
    )

    return distances


# ============================================================
# NEAREST-CENTROID PREDICTION
# ============================================================

def nearest_centroid_predictions(
    embeddings,
    centroids,
):

    distances = (
        distances_to_centroids(
            embeddings,
            centroids,
        )
    )

    predictions = np.argmin(
        distances,
        axis=1,
    )

    return (
        predictions,
        distances,
    )


# ============================================================
# CLASS DISTANCE MATRIX
# ============================================================

def centroid_distance_matrix(
    centroids,
):

    matrix = np.zeros(
        (
            NUM_CLASSES,
            NUM_CLASSES,
        ),
        dtype=np.float64,
    )

    for i in range(
        NUM_CLASSES
    ):

        for j in range(
            NUM_CLASSES
        ):

            matrix[i, j] = np.linalg.norm(
                centroids[i]
                -
                centroids[j]
            )

    return matrix


# ============================================================
# WITHIN-CLASS DISTANCES
# ============================================================

def within_class_distances(
    embeddings,
    labels,
    centroids,
):

    rows = []

    for class_id in range(
        NUM_CLASSES
    ):

        mask = (
            labels
            ==
            class_id
        )

        class_embeddings = (
            embeddings[
                mask
            ]
        )

        centroid = (
            centroids[
                class_id
            ]
        )

        distances = np.linalg.norm(
            class_embeddings
            -
            centroid,
            axis=1,
        )

        rows.append(
            {
                "class":
                    CLASS_NAMES[
                        class_id
                    ],

                "samples":
                    int(
                        len(
                            distances
                        )
                    ),

                "mean_distance_to_centroid":
                    float(
                        np.mean(
                            distances
                        )
                    ),

                "median_distance_to_centroid":
                    float(
                        np.median(
                            distances
                        )
                    ),

                "std_distance_to_centroid":
                    float(
                        np.std(
                            distances
                        )
                    ),

                "max_distance_to_centroid":
                    float(
                        np.max(
                            distances
                        )
                    ),
            }
        )

    return pd.DataFrame(
        rows
    )


# ============================================================
# PER-CLASS EMBEDDING STATISTICS
# ============================================================

def class_embedding_statistics(
    embeddings,
    labels,
    split,
):

    rows = []

    for class_id, class_name in (
        enumerate(
            CLASS_NAMES
        )
    ):

        mask = (
            labels
            ==
            class_id
        )

        class_embeddings = (
            embeddings[
                mask
            ]
        )

        if len(
            class_embeddings
        ) == 0:

            continue

        norms = np.linalg.norm(
            class_embeddings,
            axis=1,
        )

        rows.append(
            {

                "split":
                    split,

                "class":
                    class_name,

                "samples":
                    int(
                        len(
                            class_embeddings
                        )
                    ),

                "mean_embedding_norm":
                    float(
                        np.mean(
                            norms
                        )
                    ),

                "std_embedding_norm":
                    float(
                        np.std(
                            norms
                        )
                    ),

                "mean_embedding_value":
                    float(
                        np.mean(
                            class_embeddings
                        )
                    ),

                "std_embedding_value":
                    float(
                        np.std(
                            class_embeddings
                        )
                    ),
            }
        )

    return pd.DataFrame(
        rows
    )


# ============================================================
# CLASS PAIR SEPARATION RATIO
#
# For each pair:
#
#   between-class centroid distance
#
# compared against:
#
#   average within-class radius
#
# Higher ratio means better separation.
# ============================================================

def calculate_pair_separation(
    embeddings,
    labels,
    centroids,
):

    rows = []

    within_radius = {}

    for class_id in range(
        NUM_CLASSES
    ):

        mask = (
            labels
            ==
            class_id
        )

        distances = np.linalg.norm(
            embeddings[
                mask
            ]
            -
            centroids[
                class_id
            ],
            axis=1,
        )

        within_radius[
            class_id
        ] = float(
            np.mean(
                distances
            )
        )

    for i in range(
        NUM_CLASSES
    ):

        for j in range(
            i + 1,
            NUM_CLASSES,
        ):

            between_distance = (
                float(
                    np.linalg.norm(
                        centroids[i]
                        -
                        centroids[j]
                    )
                )
            )

            mean_within = (
                within_radius[i]
                +
                within_radius[j]
            ) / 2.0

            separation_ratio = (
                between_distance
                /
                (
                    mean_within
                    +
                    1e-12
                )
            )

            rows.append(
                {

                    "class_a":
                        CLASS_NAMES[i],

                    "class_b":
                        CLASS_NAMES[j],

                    "centroid_distance":
                        between_distance,

                    "mean_within_radius":
                        mean_within,

                    "separation_ratio":
                        separation_ratio,
                }
            )

    return pd.DataFrame(
        rows
    )


# ============================================================
# SAVE EMBEDDINGS
# ============================================================

def make_embedding_dataframe(
    split,
    embeddings,
    labels,
    participants,
    indices,
):

    rows = []

    for i in range(
        len(labels)
    ):

        row = {

            "split":
                split,

            "dataset_index":
                int(
                    indices[i]
                ),

            "participant_id":
                str(
                    participants[i]
                ),

            "label":
                int(
                    labels[i]
                ),

            "class":
                CLASS_NAMES[
                    int(
                        labels[i]
                    )
                ],
        }

        for dimension in range(
            EMBEDDING_DIM
        ):

            row[
                f"embedding_{dimension:03d}"
            ] = float(
                embeddings[
                    i,
                    dimension
                ]
            )

        rows.append(
            row
        )

    return pd.DataFrame(
        rows
    )


# ============================================================
# PRINT SEPARABILITY RESULTS
# ============================================================

def print_split_results(
    split,
    embeddings,
    labels,
    centroids,
):

    predictions, distances = (
        nearest_centroid_predictions(
            embeddings,
            centroids,
        )
    )

    acc = accuracy(
        labels,
        predictions,
    )

    f1 = macro_f1(
        labels,
        predictions,
    )

    print()
    print(
        "=" * 70
    )

    print(
        f"{split.upper()} NEAREST-CENTROID RESULT"
    )

    print(
        "=" * 70
    )

    print(
        f"Accuracy: "
        f"{acc:.4f}"
    )

    print(
        f"Macro-F1: "
        f"{f1:.4f}"
    )

    print()

    for class_id, name in enumerate(
        CLASS_NAMES
    ):

        class_mask = (
            labels
            ==
            class_id
        )

        if not np.any(
            class_mask
        ):

            continue

        class_predictions = (
            predictions[
                class_mask
            ]
        )

        class_recall = float(
            np.mean(
                class_predictions
                ==
                class_id
            )
        )

        print(
            f"  {name:<18}"
            f" recall={class_recall:.4f}"
        )

    return (
        predictions,
        distances,
        acc,
        f1,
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
        "V5 EMBEDDING SEPARABILITY ANALYSIS"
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

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    # --------------------------------------------------------
    # Model
    # --------------------------------------------------------

    model = load_model()

    # --------------------------------------------------------
    # Load all splits
    # --------------------------------------------------------

    print()
    print(
        "=" * 70
    )

    print(
        "LOADING ICBHI SPLITS"
    )

    print(
        "=" * 70
    )

    train_dataset = load_dataset(
        "train"
    )

    validation_dataset = load_dataset(
        "validation"
    )

    test_dataset = load_dataset(
        "test"
    )

    print()
    print(
        f"Train: "
        f"{len(train_dataset):,}"
    )

    print(
        f"Validation: "
        f"{len(validation_dataset):,}"
    )

    print(
        f"Test: "
        f"{len(test_dataset):,}"
    )

    # --------------------------------------------------------
    # Extract embeddings
    # --------------------------------------------------------

    (
        train_embeddings,
        train_labels,
        train_participants,
        train_indices,
    ) = extract_embeddings(
        model,
        train_dataset,
        "train",
    )

    (
        validation_embeddings,
        validation_labels,
        validation_participants,
        validation_indices,
    ) = extract_embeddings(
        model,
        validation_dataset,
        "validation",
    )

    (
        test_embeddings,
        test_labels,
        test_participants,
        test_indices,
    ) = extract_embeddings(
        model,
        test_dataset,
        "test",
    )

    # --------------------------------------------------------
    # Calculate TRAIN centroids
    #
    # IMPORTANT:
    #
    # Only training embeddings define the centroids.
    # Validation/test are never used to fit them.
    # --------------------------------------------------------

    train_centroids = (
        calculate_centroids(
            train_embeddings,
            train_labels,
        )
    )

    # --------------------------------------------------------
    # Print centroid distances
    # --------------------------------------------------------

    centroid_matrix = (
        centroid_distance_matrix(
            train_centroids
        )
    )

    print()
    print(
        "=" * 70
    )

    print(
        "TRAIN EMBEDDING CENTROID DISTANCES"
    )

    print(
        "=" * 70
    )

    header = (
        f"{'':<18}"
        +
        "".join(
            f"{name:<18}"
            for name in CLASS_NAMES
        )
    )

    print(
        header
    )

    for i, name in enumerate(
        CLASS_NAMES
    ):

        row = (
            f"{name:<18}"
        )

        for j in range(
            NUM_CLASSES
        ):

            row += (
                f"{centroid_matrix[i, j]:<18.4f}"
            )

        print(
            row
        )

    # --------------------------------------------------------
    # Nearest-centroid results
    # --------------------------------------------------------

    result_rows = []

    for (
        split,
        embeddings,
        labels,
    ) in [
        (
            "train",
            train_embeddings,
            train_labels,
        ),
        (
            "validation",
            validation_embeddings,
            validation_labels,
        ),
        (
            "test",
            test_embeddings,
            test_labels,
        ),
    ]:

        (
            predictions,
            distances,
            acc,
            f1,
        ) = print_split_results(
            split,
            embeddings,
            labels,
            train_centroids,
        )

        result_rows.append(
            {

                "split":
                    split,

                "nearest_centroid_accuracy":
                    acc,

                "nearest_centroid_macro_f1":
                    f1,
            }
        )

    results_df = pd.DataFrame(
        result_rows
    )

    # --------------------------------------------------------
    # Within-class compactness
    # --------------------------------------------------------

    train_within = (
        within_class_distances(
            train_embeddings,
            train_labels,
            train_centroids,
        )
    )

    print()
    print(
        "=" * 70
    )

    print(
        "TRAIN WITHIN-CLASS EMBEDDING SPREAD"
    )

    print(
        "=" * 70
    )

    print(
        train_within.to_string(
            index=False,
            float_format=lambda x:
            f"{x:.6f}",
        )
    )

    # --------------------------------------------------------
    # Pair separation
    # --------------------------------------------------------

    pair_separation = (
        calculate_pair_separation(
            train_embeddings,
            train_labels,
            train_centroids,
        )
    )

    print()
    print(
        "=" * 70
    )

    print(
        "TRAIN PAIRWISE CLASS SEPARATION"
    )

    print(
        "=" * 70
    )

    print(
        pair_separation.to_string(
            index=False,
            float_format=lambda x:
            f"{x:.6f}",
        )
    )

    # --------------------------------------------------------
    # Class statistics across splits
    # --------------------------------------------------------

    class_stats = pd.concat(
        [
            class_embedding_statistics(
                train_embeddings,
                train_labels,
                "train",
            ),

            class_embedding_statistics(
                validation_embeddings,
                validation_labels,
                "validation",
            ),

            class_embedding_statistics(
                test_embeddings,
                test_labels,
                "test",
            ),
        ],
        ignore_index=True,
    )

    print()
    print(
        "=" * 70
    )

    print(
        "EMBEDDING CLASS STATISTICS"
    )

    print(
        "=" * 70
    )

    print(
        class_stats.to_string(
            index=False,
            float_format=lambda x:
            f"{x:.6f}",
        )
    )

    # --------------------------------------------------------
    # Save embeddings
    # --------------------------------------------------------

    print()
    print(
        "Saving embeddings..."
    )

    train_embedding_df = (
        make_embedding_dataframe(
            "train",
            train_embeddings,
            train_labels,
            train_participants,
            train_indices,
        )
    )

    validation_embedding_df = (
        make_embedding_dataframe(
            "validation",
            validation_embeddings,
            validation_labels,
            validation_participants,
            validation_indices,
        )
    )

    test_embedding_df = (
        make_embedding_dataframe(
            "test",
            test_embeddings,
            test_labels,
            test_participants,
            test_indices,
        )
    )

    all_embedding_df = pd.concat(
        [
            train_embedding_df,
            validation_embedding_df,
            test_embedding_df,
        ],
        ignore_index=True,
    )

    all_embedding_df.to_csv(
        EMBEDDING_CSV,
        index=False,
    )

    # --------------------------------------------------------
    # Save centroids
    # --------------------------------------------------------

    centroid_rows = []

    for class_id, class_name in enumerate(
        CLASS_NAMES
    ):

        row = {
            "class_id":
                class_id,

            "class":
                class_name,
        }

        for dimension in range(
            EMBEDDING_DIM
        ):

            row[
                f"embedding_{dimension:03d}"
            ] = float(
                train_centroids[
                    class_id
                ][dimension]
            )

        centroid_rows.append(
            row
        )

    centroid_df = pd.DataFrame(
        centroid_rows
    )

    centroid_df.to_csv(
        CENTROID_CSV,
        index=False,
    )

    # --------------------------------------------------------
    # Save pair distances
    # --------------------------------------------------------

    pair_separation.to_csv(
        DISTANCE_CSV,
        index=False,
    )

    # --------------------------------------------------------
    # Save summary
    # --------------------------------------------------------

    results_df.to_csv(
        RESULTS_CSV,
        index=False,
    )

    class_stats.to_csv(
        CLASS_STATS_CSV,
        index=False,
    )

    # --------------------------------------------------------
    # Final interpretation helper
    # --------------------------------------------------------

    train_f1 = float(
        results_df.loc[
            results_df["split"]
            ==
            "train",
            "nearest_centroid_macro_f1",
        ].iloc[0]
    )

    validation_f1 = float(
        results_df.loc[
            results_df["split"]
            ==
            "validation",
            "nearest_centroid_macro_f1",
        ].iloc[0]
    )

    test_f1 = float(
        results_df.loc[
            results_df["split"]
            ==
            "test",
            "nearest_centroid_macro_f1",
        ].iloc[0]
    )

    print()
    print(
        "=" * 70
    )

    print(
        "SEPARABILITY SUMMARY"
    )

    print(
        "=" * 70
    )

    print(
        f"Train nearest-centroid Macro-F1: "
        f"{train_f1:.4f}"
    )

    print(
        f"Validation nearest-centroid Macro-F1: "
        f"{validation_f1:.4f}"
    )

    print(
        f"Test nearest-centroid Macro-F1: "
        f"{test_f1:.4f}"
    )

    print()

    if test_f1 < 0.25:

        print(
            "Interpretation:"
        )

        print(
            "The V5 embedding has weak direct "
            "class separability on the test set."
        )

        print(
            "This would support investigating "
            "the learned representation."
        )

    elif test_f1 < 0.40:

        print(
            "Interpretation:"
        )

        print(
            "The embedding contains some class "
            "information, but the classes remain "
            "substantially overlapping."
        )

    else:

        print(
            "Interpretation:"
        )

        print(
            "The embedding has meaningful direct "
            "class separability."
        )

        print(
            "If the original V5 classifier still "
            "performs poorly, the decision head "
            "or calibration may require attention."
        )

    # --------------------------------------------------------
    # File paths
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
        "Embeddings:"
    )

    print(
        EMBEDDING_CSV
    )

    print()
    print(
        "Class statistics:"
    )

    print(
        CLASS_STATS_CSV
    )

    print()
    print(
        "Class centroids:"
    )

    print(
        CENTROID_CSV
    )

    print()
    print(
        "Pairwise distances:"
    )

    print(
        DISTANCE_CSV
    )

    print()
    print(
        "Separability results:"
    )

    print(
        RESULTS_CSV
    )

    print()
    print(
        "=" * 70
    )

    print(
        "V5 EMBEDDING SEPARABILITY ANALYSIS COMPLETE"
    )

    print(
        "=" * 70
    )


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":

    main()