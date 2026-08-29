from pathlib import Path
import csv
import random

import numpy as np

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from option_b_dataset import build_datasets

from option_b_model import (
    OptionBModel,
    icbhi_to_attributes,
    attributes_to_icbhi,
)


# ============================================================
# COUGHVID -> ICBHI TRANSFER LEARNING
#
# Experiment:
#
#   CougVID-pretrained backbone + embedding
#                 +
#        ICBHI fine-tuning
#
# Compare against:
#
#   V5 best test Macro-F1 ~= 0.3515
#   V9 random-init test Macro-F1 ~= 0.2798
#
# IMPORTANT:
# Only initialization changes.
# The ICBHI test set is never used for tuning.
# ============================================================


VERSION = "icbhi_coughvid_transfer_v1"


# ============================================================
# REPRODUCIBILITY
# ============================================================

SEED = 42


# ============================================================
# TRAINING
#
# Keep these aligned with V9 as much as possible.
# We want initialization to be the main changed variable.
# ============================================================

BATCH_SIZE = 32

EPOCHS = 40

LEARNING_RATE = 5e-5

WEIGHT_DECAY = 5e-4

PATIENCE = 10

NUM_WORKERS = 0

GRAD_CLIP_NORM = 1.0


# ============================================================
# AUGMENTATION
# Same as V9
# ============================================================

AUGMENT_PROB = 0.50

FREQ_MASK_MAX = 6

TIME_MASK_MAX = 10

NOISE_STD = 0.003

GAIN_MIN = 0.98

GAIN_MAX = 1.02


# ============================================================
# MIXUP
# Same as V9: disabled
# ============================================================

USE_MIXUP = False

MIXUP_PROB = 0.0

MIXUP_ALPHA = 0.20


# ============================================================
# DUAL ATTRIBUTE LOSS
# Same as V9
# ============================================================

LABEL_SMOOTHING = 0.0

WHEEZE_POS_WEIGHT = 3.5

CRACKLE_POS_WEIGHT = 1.8


# ============================================================
# VALIDATION THRESHOLD SEARCH
# Same as V9
# ============================================================

THRESHOLD_MIN = 0.10

THRESHOLD_MAX = 0.90

THRESHOLD_STEP = 0.01


# ============================================================
# PATHS
# ============================================================

PROJECT_ROOT = Path(
    r"C:\Offline Edge-AI Acoustic model"
)


COUGHVID_ENCODER_PATH = (
    PROJECT_ROOT
    / "results"
    / "coughvid_pretraining"
    / "checkpoints"
    / "coughvid_pretrained_encoder.pt"
)


CHECKPOINT_DIR = (
    PROJECT_ROOT
    / "results"
    / "option_b"
    / "checkpoints"
)


BEST_MODEL_PATH = (
    CHECKPOINT_DIR
    / "option_b_coughvid_transfer_best.pt"
)


HISTORY_PATH = (
    CHECKPOINT_DIR
    / "option_b_coughvid_transfer_history.csv"
)


# ============================================================
# SEED
# ============================================================

def set_seed(seed):

    random.seed(seed)

    np.random.seed(seed)

    torch.manual_seed(seed)

    if torch.cuda.is_available():

        torch.cuda.manual_seed_all(
            seed
        )

    torch.backends.cudnn.deterministic = True

    torch.backends.cudnn.benchmark = False


# ============================================================
# DEVICE
# ============================================================

def get_device():

    if torch.cuda.is_available():

        return torch.device(
            "cuda"
        )

    return torch.device(
        "cpu"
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
            targets == predictions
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
        if tp + fp > 0
        else 0.0
    )

    recall = (
        tp / (tp + fn)
        if tp + fn > 0
        else 0.0
    )

    if precision + recall > 0:

        f1 = (
            2.0
            * precision
            * recall
            /
            (
                precision
                + recall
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
    num_classes=4,
):

    scores = []

    for class_id in range(
        num_classes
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
# PRINT CLASS METRICS
# ============================================================

def print_classification_metrics(
    targets,
    predictions,
):

    names = [
        "normal",
        "wheeze",
        "crackle",
        "wheeze_crackle",
    ]

    print()
    print(
        "ICBHI PER-CLASS METRICS"
    )

    for class_id, name in enumerate(
        names
    ):

        precision, recall, f1 = (
            class_metrics(
                targets,
                predictions,
                class_id,
            )
        )

        print(
            f"  {name:<18}"
            f" precision={precision:.4f}"
            f" recall={recall:.4f}"
            f" F1={f1:.4f}"
        )


# ============================================================
# PREDICTION DISTRIBUTION
# ============================================================

def print_prediction_distribution(
    targets,
    predictions,
):

    names = [
        "normal",
        "wheeze",
        "crackle",
        "wheeze_crackle",
    ]

    targets = np.asarray(
        targets
    )

    predictions = np.asarray(
        predictions
    )

    print()
    print(
        "PREDICTION DISTRIBUTION"
    )

    for class_id, name in enumerate(
        names
    ):

        actual = int(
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
            f"  {name:<18}"
            f" actual={actual:<5}"
            f" predicted={predicted:<5}"
        )


# ============================================================
# CONFUSION MATRIX
# ============================================================

def print_confusion_matrix(
    targets,
    predictions,
):

    matrix = np.zeros(
        (4, 4),
        dtype=np.int64,
    )

    for actual, predicted in zip(
        targets,
        predictions,
    ):

        matrix[
            int(actual),
            int(predicted)
        ] += 1

    print()
    print(
        "CONFUSION MATRIX"
    )

    print(
        "                    "
        "normal  wheeze  "
        "crackle  wheeze_crackle"
    )

    names = [
        "normal",
        "wheeze",
        "crackle",
        "wheeze_crackle",
    ]

    for i, name in enumerate(
        names
    ):

        print(
            f"{name:<18}"
            f"{matrix[i, 0]:>8}"
            f"{matrix[i, 1]:>8}"
            f"{matrix[i, 2]:>10}"
            f"{matrix[i, 3]:>15}"
        )


# ============================================================
# AUGMENTATION
# ============================================================

def augment_mel(x):

    x = x.clone()

    for i in range(
        x.size(0)
    ):

        if (
            random.random()
            >
            AUGMENT_PROB
        ):

            continue

        # ----------------------------------------------------
        # Frequency masking
        # ----------------------------------------------------

        width = random.randint(
            0,
            FREQ_MASK_MAX,
        )

        if width > 0:

            start = random.randint(
                0,
                x.size(2)
                - width,
            )

            x[
                i,
                :,
                start:
                start + width,
                :
            ] = 0.0

        # ----------------------------------------------------
        # Time masking
        # ----------------------------------------------------

        width = random.randint(
            0,
            TIME_MASK_MAX,
        )

        if width > 0:

            start = random.randint(
                0,
                x.size(3)
                - width,
            )

            x[
                i,
                :,
                :,
                start:
                start + width
            ] = 0.0

        # ----------------------------------------------------
        # Gain
        # ----------------------------------------------------

        gain = random.uniform(
            GAIN_MIN,
            GAIN_MAX,
        )

        x[i] *= gain

        # ----------------------------------------------------
        # Noise
        # ----------------------------------------------------

        if NOISE_STD > 0:

            x[i] += (
                torch.randn_like(
                    x[i]
                )
                *
                NOISE_STD
            )

    return x


# ============================================================
# ATTRIBUTE LOSS
# ============================================================

def attribute_loss(
    logits,
    targets,
    wheeze_weight,
    crackle_weight,
):

    wheeze_logits = logits[
        :,
        0
    ]

    crackle_logits = logits[
        :,
        1
    ]

    wheeze_targets = targets[
        :,
        0
    ]

    crackle_targets = targets[
        :,
        1
    ]

    # --------------------------------------------------------
    # Optional label smoothing
    # --------------------------------------------------------

    if LABEL_SMOOTHING > 0:

        wheeze_targets = (
            wheeze_targets
            *
            (1.0 - LABEL_SMOOTHING)
            +
            0.5
            *
            LABEL_SMOOTHING
        )

        crackle_targets = (
            crackle_targets
            *
            (1.0 - LABEL_SMOOTHING)
            +
            0.5
            *
            LABEL_SMOOTHING
        )

    # --------------------------------------------------------
    # Wheeze
    # --------------------------------------------------------

    wheeze_loss = (
        nn.functional
        .binary_cross_entropy_with_logits(
            wheeze_logits,
            wheeze_targets,
            pos_weight=wheeze_weight,
        )
    )

    # --------------------------------------------------------
    # Crackle
    # --------------------------------------------------------

    crackle_loss = (
        nn.functional
        .binary_cross_entropy_with_logits(
            crackle_logits,
            crackle_targets,
            pos_weight=crackle_weight,
        )
    )

    return (
        wheeze_loss
        +
        crackle_loss
    ) / 2.0


# ============================================================
# PROBABILITIES -> FOUR ICBHI CLASSES
# ============================================================

def probabilities_to_classes(
    probabilities,
    wheeze_threshold,
    crackle_threshold,
):

    wheeze = (
        probabilities[
            :,
            0
        ]
        >=
        wheeze_threshold
    ).long()

    crackle = (
        probabilities[
            :,
            1
        ]
        >=
        crackle_threshold
    ).long()

    return attributes_to_icbhi(
        wheeze,
        crackle,
    )


# ============================================================
# THRESHOLD SEARCH
# ============================================================

def find_best_thresholds(
    probabilities,
    labels,
):

    best_score = -1.0

    best_wheeze = 0.50

    best_crackle = 0.50

    threshold_values = np.arange(
        THRESHOLD_MIN,
        THRESHOLD_MAX + 0.0001,
        THRESHOLD_STEP,
    )

    for wheeze_threshold in (
        threshold_values
    ):

        for crackle_threshold in (
            threshold_values
        ):

            predictions = (
                probabilities_to_classes(
                    probabilities,
                    float(
                        wheeze_threshold
                    ),
                    float(
                        crackle_threshold
                    ),
                )
            )

            predictions = (
                predictions
                .cpu()
                .numpy()
            )

            score = macro_f1(
                labels,
                predictions,
                4,
            )

            if score > best_score:

                best_score = score

                best_wheeze = float(
                    wheeze_threshold
                )

                best_crackle = float(
                    crackle_threshold
                )

    return (
        best_wheeze,
        best_crackle,
        best_score,
    )


# ============================================================
# LOAD ICBHI DATA
# ============================================================

def create_loaders():

    print()
    print(
        "=" * 70
    )

    print(
        "LOADING ICBHI DATASETS"
    )

    print(
        "=" * 70
    )

    icbhi_train, _ = (
        build_datasets(
            split="train"
        )
    )

    icbhi_validation, _ = (
        build_datasets(
            split="validation"
        )
    )

    icbhi_test, _ = (
        build_datasets(
            split="test"
        )
    )

    pin_memory = (
        torch.cuda.is_available()
    )

    train_loader = DataLoader(
        icbhi_train,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=NUM_WORKERS,
        pin_memory=pin_memory,
    )

    validation_loader = DataLoader(
        icbhi_validation,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=pin_memory,
    )

    test_loader = DataLoader(
        icbhi_test,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=pin_memory,
    )

    print()
    print(
        f"ICBHI train: "
        f"{len(icbhi_train):,}"
    )

    print(
        f"ICBHI validation: "
        f"{len(icbhi_validation):,}"
    )

    print(
        f"ICBHI test: "
        f"{len(icbhi_test):,}"
    )

    return (
        train_loader,
        validation_loader,
        test_loader,
    )


# ============================================================
# LOAD COUGHVID PRETRAINED ENCODER
# ============================================================

def load_pretrained_encoder(
    model,
    device,
):

    print()
    print(
        "=" * 70
    )

    print(
        "LOADING COUGHVID PRETRAINED ENCODER"
    )

    print(
        "=" * 70
    )

    if not COUGHVID_ENCODER_PATH.exists():

        raise FileNotFoundError(
            "CougVID pretrained encoder "
            "not found:\n"
            f"{COUGHVID_ENCODER_PATH}"
        )

    print()
    print(
        "Checkpoint:"
    )

    print(
        COUGHVID_ENCODER_PATH
    )

    checkpoint = torch.load(
        COUGHVID_ENCODER_PATH,
        map_location=device,
        weights_only=False,
    )

    # --------------------------------------------------------
    # Preferred format created by our pretrain_coughvid.py
    # --------------------------------------------------------

    if (
        isinstance(
            checkpoint,
            dict
        )
        and
        "encoder_state_dict"
        in checkpoint
    ):

        encoder_state = (
            checkpoint[
                "encoder_state_dict"
            ]
        )

        if (
            "backbone"
            not in encoder_state
            or
            "embedding"
            not in encoder_state
        ):

            raise ValueError(
                "Checkpoint contains "
                "'encoder_state_dict' "
                "but it is missing "
                "'backbone' or 'embedding'."
            )

        backbone_state = (
            encoder_state[
                "backbone"
            ]
        )

        embedding_state = (
            encoder_state[
                "embedding"
            ]
        )

        model.backbone.load_state_dict(
            backbone_state,
            strict=True,
        )

        model.embedding.load_state_dict(
            embedding_state,
            strict=True,
        )

        epoch = checkpoint.get(
            "epoch",
            "unknown",
        )

        score = checkpoint.get(
            "best_validation_macro_f1",
            "unknown",
        )

        print()
        print(
            "✓ Encoder loaded successfully"
        )

        print(
            f"  CougVID epoch: "
            f"{epoch}"
        )

        print(
            f"  CougVID validation Macro-F1: "
            f"{score}"
        )

        print(
            "  Loaded components:"
        )

        print(
            "    backbone"
        )

        print(
            "    embedding"
        )

        print(
            "  ICBHI classification head:"
        )

        print(
            "    randomly initialized"
        )

        return

    # --------------------------------------------------------
    # Fallback: full model checkpoint
    # --------------------------------------------------------

    if (
        isinstance(
            checkpoint,
            dict
        )
        and
        "model_state_dict"
        in checkpoint
    ):

        state = (
            checkpoint[
                "model_state_dict"
            ]
        )

        filtered = {}

        for key, value in state.items():

            if (
                key.startswith(
                    "backbone."
                )
                or
                key.startswith(
                    "embedding."
                )
            ):

                filtered[
                    key
                ] = value

        if not filtered:

            raise ValueError(
                "Checkpoint contains "
                "model_state_dict but "
                "no backbone/embedding "
                "weights were found."
            )

        current_state = (
            model.state_dict()
        )

        for key, value in filtered.items():

            if key not in current_state:

                raise ValueError(
                    "Unexpected pretrained "
                    f"parameter: {key}"
                )

            if (
                current_state[key].shape
                !=
                value.shape
            ):

                raise ValueError(
                    f"Shape mismatch for "
                    f"{key}: "
                    f"checkpoint="
                    f"{tuple(value.shape)}, "
                    f"model="
                    f"{tuple(current_state[key].shape)}"
                )

            current_state[
                key
            ] = value

        model.load_state_dict(
            current_state,
            strict=True,
        )

        print()
        print(
            "✓ Encoder weights extracted "
            "from model_state_dict"
        )

        print(
            "  ICBHI classification head "
            "remains randomly initialized."
        )

        return

    raise ValueError(
        "Unsupported CougVID checkpoint format."
    )


# ============================================================
# TRAIN EPOCH
# ============================================================

def train_epoch(
    model,
    loader,
    optimizer,
    device,
    wheeze_weight,
    crackle_weight,
    scaler,
    use_amp,
):

    model.train()

    total_loss = 0.0

    total_samples = 0

    targets_all = []

    predictions_all = []

    for batch in loader:

        x = batch[
            "x"
        ].to(
            device,
            non_blocking=True,
        )

        labels = batch[
            "label"
        ].to(
            device,
            non_blocking=True,
        )

        targets = (
            icbhi_to_attributes(
                labels
            )
        )

        # ----------------------------------------------------
        # Training-only augmentation
        # ----------------------------------------------------

        x = augment_mel(x)

        optimizer.zero_grad(
            set_to_none=True
        )

        # ----------------------------------------------------
        # Forward
        # ----------------------------------------------------

        if use_amp:

            with torch.amp.autocast(
                device_type="cuda",
                dtype=torch.float16,
            ):

                logits = model(x)

                loss = attribute_loss(
                    logits,
                    targets,
                    wheeze_weight,
                    crackle_weight,
                )

            scaler.scale(
                loss
            ).backward()

            scaler.unscale_(
                optimizer
            )

            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                GRAD_CLIP_NORM,
            )

            scaler.step(
                optimizer
            )

            scaler.update()

        else:

            logits = model(x)

            loss = attribute_loss(
                logits,
                targets,
                wheeze_weight,
                crackle_weight,
            )

            loss.backward()

            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                GRAD_CLIP_NORM,
            )

            optimizer.step()

        # ----------------------------------------------------
        # Metrics
        # ----------------------------------------------------

        batch_size = (
            x.size(0)
        )

        total_loss += (
            loss.item()
            *
            batch_size
        )

        total_samples += (
            batch_size
        )

        probabilities = torch.sigmoid(
            logits
        )

        binary_predictions = (
            probabilities
            >=
            0.50
        ).long()

        four_class_predictions = (
            attributes_to_icbhi(
                binary_predictions[
                    :,
                    0
                ],
                binary_predictions[
                    :,
                    1
                ],
            )
        )

        targets_all.extend(
            labels
            .detach()
            .cpu()
            .numpy()
            .tolist()
        )

        predictions_all.extend(
            four_class_predictions
            .detach()
            .cpu()
            .numpy()
            .tolist()
        )

    train_loss = (
        total_loss
        /
        max(
            total_samples,
            1,
        )
    )

    train_accuracy = accuracy(
        targets_all,
        predictions_all,
    )

    train_f1 = macro_f1(
        targets_all,
        predictions_all,
    )

    return (
        train_loss,
        train_accuracy,
        train_f1,
    )


# ============================================================
# EVALUATE
# ============================================================

@torch.no_grad()
def evaluate(
    model,
    loader,
    device,
    wheeze_threshold=0.50,
    crackle_threshold=0.50,
):

    model.eval()

    total_loss = 0.0

    total_samples = 0

    probabilities_all = []

    labels_all = []

    wheeze_weight = torch.tensor(
        WHEEZE_POS_WEIGHT,
        dtype=torch.float32,
        device=device,
    )

    crackle_weight = torch.tensor(
        CRACKLE_POS_WEIGHT,
        dtype=torch.float32,
        device=device,
    )

    for batch in loader:

        x = batch[
            "x"
        ].to(
            device,
            non_blocking=True,
        )

        labels = batch[
            "label"
        ].to(
            device,
            non_blocking=True,
        )

        targets = (
            icbhi_to_attributes(
                labels
            )
        )

        logits = model(x)

        loss = attribute_loss(
            logits,
            targets,
            wheeze_weight,
            crackle_weight,
        )

        batch_size = (
            x.size(0)
        )

        total_loss += (
            loss.item()
            *
            batch_size
        )

        total_samples += (
            batch_size
        )

        probabilities_all.append(
            torch.sigmoid(
                logits
            ).cpu()
        )

        labels_all.append(
            labels.cpu()
        )

    average_loss = (
        total_loss
        /
        max(
            total_samples,
            1,
        )
    )

    probabilities = torch.cat(
        probabilities_all,
        dim=0,
    )

    labels = torch.cat(
        labels_all,
        dim=0,
    ).numpy()

    predictions = (
        probabilities_to_classes(
            probabilities,
            wheeze_threshold,
            crackle_threshold,
        )
        .numpy()
    )

    evaluation_accuracy = (
        accuracy(
            labels,
            predictions,
        )
    )

    evaluation_f1 = (
        macro_f1(
            labels,
            predictions,
        )
    )

    return (
        average_loss,
        evaluation_accuracy,
        evaluation_f1,
        probabilities,
        labels,
        predictions,
    )


# ============================================================
# HISTORY
# ============================================================

def initialize_history():

    CHECKPOINT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    with open(
        HISTORY_PATH,
        "w",
        newline="",
    ) as file:

        writer = csv.writer(
            file
        )

        writer.writerow([
            "epoch",
            "train_loss",
            "train_accuracy",
            "train_macro_f1",
            "val_loss",
            "val_accuracy",
            "val_macro_f1",
            "wheeze_threshold",
            "crackle_threshold",
            "learning_rate",
        ])


def append_history(
    values,
):

    with open(
        HISTORY_PATH,
        "a",
        newline="",
    ) as file:

        writer = csv.writer(
            file
        )

        writer.writerow(
            values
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
        "ICBHI COUGHVID TRANSFER LEARNING"
    )

    print(
        "=" * 70
    )

    # --------------------------------------------------------
    # Seed
    # --------------------------------------------------------

    set_seed(
        SEED
    )

    # --------------------------------------------------------
    # Device
    # --------------------------------------------------------

    device = get_device()

    print()
    print(
        f"Device: {device}"
    )

    if device.type == "cuda":

        print(
            f"GPU: "
            f"{torch.cuda.get_device_name(0)}"
        )

        print(
            f"CUDA: "
            f"{torch.version.cuda}"
        )

        print(
            f"GPU count: "
            f"{torch.cuda.device_count()}"
        )

    # --------------------------------------------------------
    # Experiment configuration
    # --------------------------------------------------------

    print()
    print(
        "TRANSFER EXPERIMENT"
    )

    print(
        "  Encoder initialization:"
    )

    print(
        "    COUGHVID PRETRAINED"
    )

    print(
        "  ICBHI classification head:"
    )

    print(
        "    RANDOMLY INITIALIZED"
    )

    print()
    print(
        "V9 training settings retained:"
    )

    print(
        f"  Batch size: {BATCH_SIZE}"
    )

    print(
        f"  Epochs: {EPOCHS}"
    )

    print(
        f"  Learning rate: "
        f"{LEARNING_RATE}"
    )

    print(
        f"  Weight decay: "
        f"{WEIGHT_DECAY}"
    )

    print(
        f"  Wheeze positive weight: "
        f"{WHEEZE_POS_WEIGHT}"
    )

    print(
        f"  Crackle positive weight: "
        f"{CRACKLE_POS_WEIGHT}"
    )

    print(
        f"  MixUp: "
        f"{USE_MIXUP}"
    )

    # --------------------------------------------------------
    # Data
    # --------------------------------------------------------

    (
        train_loader,
        validation_loader,
        test_loader,
    ) = create_loaders()

    # --------------------------------------------------------
    # Model
    # --------------------------------------------------------

    print()
    print(
        "=" * 70
    )

    print(
        "CREATING ICBHI MODEL"
    )

    print(
        "=" * 70
    )

    model = OptionBModel().to(
        device
    )

    total_parameters = sum(
        parameter.numel()
        for parameter
        in model.parameters()
    )

    trainable_parameters = sum(
        parameter.numel()
        for parameter
        in model.parameters()
        if parameter.requires_grad
    )

    print()
    print(
        f"Total parameters: "
        f"{total_parameters:,}"
    )

    print(
        f"Trainable parameters: "
        f"{trainable_parameters:,}"
    )

    # --------------------------------------------------------
    # Load CougVID encoder
    # --------------------------------------------------------

    load_pretrained_encoder(
        model,
        device,
    )

    # --------------------------------------------------------
    # Verify parameter loading
    # --------------------------------------------------------

    print()
    print(
        "Testing pretrained encoder "
        "forward pass..."
    )

    model.eval()

    with torch.no_grad():

        test_tensor = torch.randn(
            2,
            1,
            128,
            188,
            device=device,
        )

        test_logits = model(
            test_tensor
        )

    print(
        f"Test input shape: "
        f"{tuple(test_tensor.shape)}"
    )

    print(
        f"Test output shape: "
        f"{tuple(test_logits.shape)}"
    )

    if tuple(
        test_logits.shape
    ) != (2, 2):

        raise RuntimeError(
            "Unexpected model output "
            f"shape: "
            f"{tuple(test_logits.shape)}"
        )

    print(
        "✓ Forward pass verified"
    )

    # --------------------------------------------------------
    # Loss weights
    # --------------------------------------------------------

    wheeze_weight = torch.tensor(
        WHEEZE_POS_WEIGHT,
        dtype=torch.float32,
        device=device,
    )

    crackle_weight = torch.tensor(
        CRACKLE_POS_WEIGHT,
        dtype=torch.float32,
        device=device,
    )

    # --------------------------------------------------------
    # Optimizer
    #
    # IMPORTANT:
    # We fine-tune the entire pretrained encoder.
    # We are NOT freezing it.
    # --------------------------------------------------------

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
    )

    scheduler = (
        torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode="max",
            factor=0.5,
            patience=3,
            min_lr=1e-6,
        )
    )

    # --------------------------------------------------------
    # AMP
    # --------------------------------------------------------

    use_amp = (
        device.type == "cuda"
    )

    scaler = None

    if use_amp:

        scaler = torch.amp.GradScaler(
            "cuda"
        )

    print()
    print(
        f"Mixed precision: "
        f"{'enabled' if use_amp else 'disabled'}"
    )

    # --------------------------------------------------------
    # History
    # --------------------------------------------------------

    initialize_history()

    # --------------------------------------------------------
    # Best model tracking
    # --------------------------------------------------------

    best_score = -1.0

    best_epoch = 0

    best_wheeze_threshold = 0.50

    best_crackle_threshold = 0.50

    patience_counter = 0

    # ========================================================
    # TRAIN LOOP
    # ========================================================

    for epoch in range(
        1,
        EPOCHS + 1,
    ):

        print()
        print(
            "=" * 70
        )

        print(
            f"EPOCH {epoch}/{EPOCHS}"
        )

        print(
            "=" * 70
        )

        # ----------------------------------------------------
        # Train
        # ----------------------------------------------------

        (
            train_loss,
            train_accuracy,
            train_f1,
        ) = train_epoch(
            model,
            train_loader,
            optimizer,
            device,
            wheeze_weight,
            crackle_weight,
            scaler,
            use_amp,
        )

        # ----------------------------------------------------
        # Validation probabilities
        #
        # Initial 0.5 thresholds only used to obtain
        # probabilities; we then tune thresholds on validation.
        # ----------------------------------------------------

        (
            val_loss,
            _,
            _,
            val_probabilities,
            val_labels,
            _,
        ) = evaluate(
            model,
            validation_loader,
            device,
            0.50,
            0.50,
        )

        # ----------------------------------------------------
        # Validation threshold search
        # ----------------------------------------------------

        (
            wheeze_threshold,
            crackle_threshold,
            threshold_score,
        ) = find_best_thresholds(
            val_probabilities,
            val_labels,
        )

        # ----------------------------------------------------
        # Evaluate using tuned thresholds
        # ----------------------------------------------------

        (
            _,
            val_accuracy,
            val_f1,
            _,
            _,
            val_predictions,
        ) = evaluate(
            model,
            validation_loader,
            device,
            wheeze_threshold,
            crackle_threshold,
        )

        # ----------------------------------------------------
        # Scheduler
        # ----------------------------------------------------

        scheduler.step(
            val_f1
        )

        learning_rate = (
            optimizer
            .param_groups[0]
            ["lr"]
        )

        # ----------------------------------------------------
        # Report
        # ----------------------------------------------------

        print()
        print(
            "ICBHI"
        )

        print(
            f"  Train loss: "
            f"{train_loss:.4f}"
        )

        print(
            f"  Train accuracy: "
            f"{train_accuracy:.4f}"
        )

        print(
            f"  Train macro-F1: "
            f"{train_f1:.4f}"
        )

        print(
            f"  Val loss: "
            f"{val_loss:.4f}"
        )

        print(
            f"  Val accuracy: "
            f"{val_accuracy:.4f}"
        )

        print(
            f"  Val macro-F1: "
            f"{val_f1:.4f}"
        )

        print(
            f"  Threshold-search score: "
            f"{threshold_score:.4f}"
        )

        print(
            f"  Wheeze threshold: "
            f"{wheeze_threshold:.2f}"
        )

        print(
            f"  Crackle threshold: "
            f"{crackle_threshold:.2f}"
        )

        print(
            f"  Learning rate: "
            f"{learning_rate:.7f}"
        )

        print_classification_metrics(
            val_labels,
            val_predictions,
        )

        print_prediction_distribution(
            val_labels,
            val_predictions,
        )

        # ----------------------------------------------------
        # History
        # ----------------------------------------------------

        append_history([
            epoch,
            train_loss,
            train_accuracy,
            train_f1,
            val_loss,
            val_accuracy,
            val_f1,
            wheeze_threshold,
            crackle_threshold,
            learning_rate,
        ])

        # ----------------------------------------------------
        # Save best checkpoint
        # ----------------------------------------------------

        if val_f1 > best_score:

            best_score = val_f1

            best_epoch = epoch

            best_wheeze_threshold = (
                wheeze_threshold
            )

            best_crackle_threshold = (
                crackle_threshold
            )

            patience_counter = 0

            checkpoint = {

                "version":
                    VERSION,

                "epoch":
                    epoch,

                "model_state_dict":
                    model.state_dict(),

                "optimizer_state_dict":
                    optimizer.state_dict(),

                "best_validation_score":
                    float(
                        best_score
                    ),

                "wheeze_threshold":
                    float(
                        best_wheeze_threshold
                    ),

                "crackle_threshold":
                    float(
                        best_crackle_threshold
                    ),

                "initialization":
                    "coughvid_pretrained",

                "pretrained_encoder":
                    str(
                        COUGHVID_ENCODER_PATH
                    ),

                "config": {

                    "seed":
                        SEED,

                    "batch_size":
                        BATCH_SIZE,

                    "epochs":
                        EPOCHS,

                    "learning_rate":
                        LEARNING_RATE,

                    "weight_decay":
                        WEIGHT_DECAY,

                    "patience":
                        PATIENCE,

                    "augment_prob":
                        AUGMENT_PROB,

                    "freq_mask_max":
                        FREQ_MASK_MAX,

                    "time_mask_max":
                        TIME_MASK_MAX,

                    "noise_std":
                        NOISE_STD,

                    "gain_min":
                        GAIN_MIN,

                    "gain_max":
                        GAIN_MAX,

                    "use_mixup":
                        USE_MIXUP,

                    "label_smoothing":
                        LABEL_SMOOTHING,

                    "wheeze_pos_weight":
                        WHEEZE_POS_WEIGHT,

                    "crackle_pos_weight":
                        CRACKLE_POS_WEIGHT,

                    "threshold_min":
                        THRESHOLD_MIN,

                    "threshold_max":
                        THRESHOLD_MAX,

                    "threshold_step":
                        THRESHOLD_STEP,

                    "transfer_learning":
                        True,
                },
            }

            if scaler is not None:

                checkpoint[
                    "scaler_state_dict"
                ] = (
                    scaler.state_dict()
                )

            torch.save(
                checkpoint,
                BEST_MODEL_PATH,
            )

            print()
            print(
                "✓ BEST COUGHVID-TRANSFER "
                "MODEL SAVED"
            )

            print(
                f"  Score: "
                f"{best_score:.4f}"
            )

            print(
                f"  Epoch: "
                f"{best_epoch}"
            )

            print(
                f"  Path: "
                f"{BEST_MODEL_PATH}"
            )

        else:

            patience_counter += 1

            print()
            print(
                "No improvement."
            )

            print(
                f"Patience: "
                f"{patience_counter}/{PATIENCE}"
            )

        # ----------------------------------------------------
        # Early stopping
        # ----------------------------------------------------

        if (
            patience_counter
            >= PATIENCE
        ):

            print()
            print(
                "=" * 70
            )

            print(
                "EARLY STOPPING"
            )

            print(
                "=" * 70
            )

            break

    # ========================================================
    # FINAL TEST
    # ========================================================

    print()
    print(
        "=" * 70
    )

    print(
        "FINAL ICBHI TEST — COUGHVID TRANSFER"
    )

    print(
        "=" * 70
    )

    if not BEST_MODEL_PATH.exists():

        raise FileNotFoundError(
            "Best transfer-learning "
            "checkpoint was not created."
        )

    # --------------------------------------------------------
    # Load best validation checkpoint
    # --------------------------------------------------------

    checkpoint = torch.load(
        BEST_MODEL_PATH,
        map_location=device,
        weights_only=False,
    )

    model.load_state_dict(
        checkpoint[
            "model_state_dict"
        ]
    )

    best_wheeze_threshold = (
        checkpoint[
            "wheeze_threshold"
        ]
    )

    best_crackle_threshold = (
        checkpoint[
            "crackle_threshold"
        ]
    )

    print()
    print(
        f"Loaded best checkpoint "
        f"from epoch "
        f"{checkpoint['epoch']}"
    )

    print(
        f"Best validation Macro-F1: "
        f"{checkpoint['best_validation_score']:.4f}"
    )

    print(
        f"Wheeze threshold: "
        f"{best_wheeze_threshold:.2f}"
    )

    print(
        f"Crackle threshold: "
        f"{best_crackle_threshold:.2f}"
    )

    # --------------------------------------------------------
    # FINAL TEST
    #
    # This is the first time the test set is used.
    # --------------------------------------------------------

    (
        test_loss,
        test_accuracy,
        test_f1,
        _,
        test_labels,
        test_predictions,
    ) = evaluate(
        model,
        test_loader,
        device,
        best_wheeze_threshold,
        best_crackle_threshold,
    )

    print()
    print(
        "ICBHI TEST"
    )

    print(
        f"  Loss: "
        f"{test_loss:.4f}"
    )

    print(
        f"  Accuracy: "
        f"{test_accuracy:.4f}"
    )

    print(
        f"  Macro-F1: "
        f"{test_f1:.4f}"
    )

    print_classification_metrics(
        test_labels,
        test_predictions,
    )

    print_prediction_distribution(
        test_labels,
        test_predictions,
    )

    print_confusion_matrix(
        test_labels,
        test_predictions,
    )

    # --------------------------------------------------------
    # Baseline comparison
    # --------------------------------------------------------

    V5_BASELINE = 0.3515

    V9_BASELINE = 0.2798

    print()
    print(
        "=" * 70
    )

    print(
        "BASELINE COMPARISON"
    )

    print(
        "=" * 70
    )

    print(
        f"V5 best known test Macro-F1: "
        f"{V5_BASELINE:.4f}"
    )

    print(
        f"V9 random-init test Macro-F1: "
        f"{V9_BASELINE:.4f}"
    )

    print(
        f"CougVID-transfer test Macro-F1: "
        f"{test_f1:.4f}"
    )

    print()

    print(
        f"Transfer vs V5: "
        f"{test_f1 - V5_BASELINE:+.4f}"
    )

    print(
        f"Transfer vs V9: "
        f"{test_f1 - V9_BASELINE:+.4f}"
    )

    print()
    print(
        "Interpretation:"
    )

    if test_f1 > V5_BASELINE:

        print(
            "✓ COUGHVID TRANSFER BEATS "
            "THE CURRENT V5 BASELINE."
        )

    elif test_f1 > V9_BASELINE:

        print(
            "✓ COUGHVID TRANSFER BEATS "
            "V9 RANDOM INITIALIZATION, "
            "BUT DOES NOT YET BEAT V5."
        )

    else:

        print(
            "✗ COUGHVID TRANSFER DOES NOT "
            "BEAT THE CURRENT BASELINES."
        )

    # --------------------------------------------------------
    # Final
    # --------------------------------------------------------

    print()
    print(
        "=" * 70
    )

    print(
        "COUGHVID -> ICBHI TRANSFER COMPLETE"
    )

    print(
        "=" * 70
    )

    print()
    print(
        "Best checkpoint:"
    )

    print(
        BEST_MODEL_PATH
    )

    print()
    print(
        "History:"
    )

    print(
        HISTORY_PATH
    )


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":
    main()