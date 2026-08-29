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
# OPTION B V9
# ICBHI DUAL-ATTRIBUTE GENERALIZATION TRAINING
# ============================================================

VERSION = "option_b_v9"

SEED = 42

BATCH_SIZE = 32

EPOCHS = 40

LEARNING_RATE = 5e-5

WEIGHT_DECAY = 5e-4

NUM_WORKERS = 0

PATIENCE = 10

GRAD_CLIP_NORM = 1.0


# ============================================================
# AUGMENTATION
# ============================================================

AUGMENT_PROB = 0.50

FREQ_MASK_MAX = 6

TIME_MASK_MAX = 10

NOISE_STD = 0.003

GAIN_MIN = 0.98

GAIN_MAX = 1.02


# ============================================================
# MIXUP
# ============================================================

# Disabled in V9 because V8 showed poor crackle and
# wheeze_crackle generalization.

USE_MIXUP = False

MIXUP_PROB = 0.0

MIXUP_ALPHA = 0.20


# ============================================================
# ATTRIBUTE LOSS
# ============================================================

# No label smoothing in V9.
LABEL_SMOOTHING = 0.0

# Stronger positive weighting than V8.
#
# V8:
#   wheeze  = 1.8
#   crackle = 1.2
#
# V9:
#   wheeze  = 3.5
#   crackle = 1.8

WHEEZE_POS_WEIGHT = 3.5

CRACKLE_POS_WEIGHT = 1.8


# ============================================================
# THRESHOLD SEARCH
# ============================================================

# Search more finely than V8.
THRESHOLD_MIN = 0.10

THRESHOLD_MAX = 0.90

THRESHOLD_STEP = 0.01


# ============================================================
# CHECKPOINTS
# ============================================================

CHECKPOINT_DIR = Path(
    r".\results\option_b\checkpoints"
)

BEST_MODEL_PATH = (
    CHECKPOINT_DIR
    /
    "option_b_v9_best.pt"
)

HISTORY_PATH = (
    CHECKPOINT_DIR
    /
    "option_b_v9_history.csv"
)


# ============================================================
# REPRODUCIBILITY
# ============================================================

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# ============================================================
# DEVICE
# ============================================================

def get_device():

    if torch.cuda.is_available():
        return torch.device("cuda")

    return torch.device("cpu")


# ============================================================
# METRICS
# ============================================================

def accuracy(
    targets,
    predictions,
):

    targets = np.asarray(targets)
    predictions = np.asarray(predictions)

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

    targets = np.asarray(targets)
    predictions = np.asarray(predictions)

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

    if precision + recall > 0:

        f1 = (
            2.0
            * precision
            * recall
            /
            (precision + recall)
        )

    else:

        f1 = 0.0

    return (
        precision,
        recall,
        f1,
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

        _, _, f1 = class_metrics(
            targets,
            predictions,
            class_id,
        )

        scores.append(f1)

    if not scores:
        return 0.0

    return float(
        np.mean(scores)
    )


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

    print()
    print(
        "PREDICTION DISTRIBUTION"
    )

    targets = np.asarray(targets)
    predictions = np.asarray(predictions)

    for class_id, name in enumerate(
        names
    ):

        actual = int(
            np.sum(
                targets == class_id
            )
        )

        predicted = int(
            np.sum(
                predictions == class_id
            )
        )

        print(
            f"  {name:<18}"
            f" actual={actual:<5}"
            f" predicted={predicted:<5}"
        )


def print_confusion_matrix(
    targets,
    predictions,
):

    matrix = np.zeros(
        (4, 4),
        dtype=np.int64,
    )

    targets = np.asarray(targets)
    predictions = np.asarray(predictions)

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

    """
    Training-only augmentation.

    Validation and test data never enter this function.
    """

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
        # Frequency mask
        # ----------------------------------------------------

        frequency_width = random.randint(
            0,
            FREQ_MASK_MAX,
        )

        if frequency_width > 0:

            start = random.randint(
                0,
                x.size(2)
                - frequency_width,
            )

            x[
                i,
                :,
                start:
                start + frequency_width,
                :
            ] = 0.0

        # ----------------------------------------------------
        # Time mask
        # ----------------------------------------------------

        time_width = random.randint(
            0,
            TIME_MASK_MAX,
        )

        if time_width > 0:

            start = random.randint(
                0,
                x.size(3)
                - time_width,
            )

            x[
                i,
                :,
                :,
                start:
                start + time_width
            ] = 0.0

        # ----------------------------------------------------
        # Small gain change
        # ----------------------------------------------------

        gain = random.uniform(
            GAIN_MIN,
            GAIN_MAX,
        )

        x[i] *= gain

        # ----------------------------------------------------
        # Small noise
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
# OPTIONAL MIXUP
# ============================================================

def mixup(
    x,
    targets,
):

    lam = np.random.beta(
        MIXUP_ALPHA,
        MIXUP_ALPHA,
    )

    indices = torch.randperm(
        x.size(0),
        device=x.device,
    )

    mixed_x = (
        lam * x
        +
        (1.0 - lam)
        * x[indices]
    )

    targets_a = targets
    targets_b = targets[indices]

    return (
        mixed_x,
        targets_a,
        targets_b,
        float(lam),
    )


# ============================================================
# ATTRIBUTE LOSS
# ============================================================

def attribute_loss(
    logits,
    targets,
    wheeze_weight,
    crackle_weight,
):

    wheeze_logits = logits[:, 0]
    crackle_logits = logits[:, 1]

    wheeze_targets = targets[:, 0]
    crackle_targets = targets[:, 1]

    # --------------------------------------------------------
    # Label smoothing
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
    # Wheeze BCE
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
    # Crackle BCE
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
# ATTRIBUTE → ICBHI
# ============================================================

def probabilities_to_classes(
    probabilities,
    wheeze_threshold,
    crackle_threshold,
):

    wheeze = (
        probabilities[:, 0]
        >=
        wheeze_threshold
    ).long()

    crackle = (
        probabilities[:, 1]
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
                    float(wheeze_threshold),
                    float(crackle_threshold),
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

                best_wheeze = (
                    float(
                        wheeze_threshold
                    )
                )

                best_crackle = (
                    float(
                        crackle_threshold
                    )
                )

    return (
        best_wheeze,
        best_crackle,
        best_score,
    )


# ============================================================
# AMP
# ============================================================

def create_amp(
    device
):

    use_amp = (
        device.type == "cuda"
    )

    scaler = None

    if use_amp:

        scaler = torch.amp.GradScaler(
            "cuda"
        )

    return (
        scaler,
        use_amp,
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

        x = batch["x"].to(
            device,
            non_blocking=True,
        )

        labels = batch["label"].to(
            device,
            non_blocking=True,
        )

        targets = (
            icbhi_to_attributes(
                labels
            )
        )

        # ----------------------------------------------------
        # Augmentation
        # ----------------------------------------------------

        x = augment_mel(x)

        # ----------------------------------------------------
        # MixUp is disabled in V9.
        # The branch remains here so the code stays extensible.
        # ----------------------------------------------------

        use_mixup_now = (
            USE_MIXUP
            and
            random.random()
            <
            MIXUP_PROB
        )

        if use_mixup_now:

            (
                x,
                targets_a,
                targets_b,
                lam,
            ) = mixup(
                x,
                targets,
            )

        optimizer.zero_grad(
            set_to_none=True
        )

        # ----------------------------------------------------
        # Forward + loss
        # ----------------------------------------------------

        if use_amp:

            with torch.amp.autocast(
                device_type="cuda",
                dtype=torch.float16,
            ):

                logits = model(x)

                if use_mixup_now:

                    loss_a = attribute_loss(
                        logits,
                        targets_a,
                        wheeze_weight,
                        crackle_weight,
                    )

                    loss_b = attribute_loss(
                        logits,
                        targets_b,
                        wheeze_weight,
                        crackle_weight,
                    )

                    loss = (
                        lam * loss_a
                        +
                        (1.0 - lam)
                        * loss_b
                    )

                else:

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

            if use_mixup_now:

                loss_a = attribute_loss(
                    logits,
                    targets_a,
                    wheeze_weight,
                    crackle_weight,
                )

                loss_b = attribute_loss(
                    logits,
                    targets_b,
                    wheeze_weight,
                    crackle_weight,
                )

                loss = (
                    lam * loss_a
                    +
                    (1.0 - lam)
                    * loss_b
                )

            else:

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

        batch_size = x.size(0)

        total_loss += (
            loss.item()
            *
            batch_size
        )

        total_samples += batch_size

        probabilities = torch.sigmoid(
            logits
        )

        # Training metric is informational only.
        # Validation thresholds determine checkpoint selection.

        binary_predictions = (
            probabilities
            >=
            0.5
        ).long()

        four_class_predictions = (
            attributes_to_icbhi(
                binary_predictions[:, 0],
                binary_predictions[:, 1],
            )
        )

        targets_all.extend(
            labels.detach()
            .cpu()
            .numpy()
            .tolist()
        )

        predictions_all.extend(
            four_class_predictions.detach()
            .cpu()
            .numpy()
            .tolist()
        )

    train_loss = (
        total_loss
        /
        max(total_samples, 1)
    )

    train_accuracy = accuracy(
        targets_all,
        predictions_all,
    )

    train_f1 = macro_f1(
        targets_all,
        predictions_all,
        4,
    )

    return (
        train_loss,
        train_accuracy,
        train_f1,
    )


# ============================================================
# EVALUATION
# ============================================================

@torch.no_grad()
def evaluate(
    model,
    loader,
    device,
    wheeze_threshold=0.5,
    crackle_threshold=0.5,
):

    model.eval()

    total_loss = 0.0
    total_samples = 0

    probabilities_all = []
    labels_all = []

    # Fixed evaluation weights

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

        x = batch["x"].to(
            device,
            non_blocking=True,
        )

        labels = batch["label"].to(
            device,
            non_blocking=True,
        )

        targets = (
            icbhi_to_attributes(
                labels
            )
        )

        logits = model(x)

        probabilities = torch.sigmoid(
            logits
        )

        loss = attribute_loss(
            logits,
            targets,
            wheeze_weight,
            crackle_weight,
        )

        batch_size = x.size(0)

        total_loss += (
            loss.item()
            *
            batch_size
        )

        total_samples += batch_size

        probabilities_all.append(
            probabilities.cpu()
        )

        labels_all.append(
            labels.cpu()
        )

    average_loss = (
        total_loss
        /
        max(total_samples, 1)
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

    evaluation_accuracy = accuracy(
        labels,
        predictions,
    )

    evaluation_f1 = macro_f1(
        labels,
        predictions,
        4,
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
# DATA LOADERS
# ============================================================

def create_loaders():

    print()
    print("=" * 70)
    print("LOADING V9 ICBHI DATASETS")
    print("=" * 70)

    (
        icbhi_train,
        _,
    ) = build_datasets(
        split="train"
    )

    (
        icbhi_validation,
        _,
    ) = build_datasets(
        split="validation"
    )

    (
        icbhi_test,
        _,
    ) = build_datasets(
        split="test"
    )

    pin_memory = torch.cuda.is_available()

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
# SAVE HISTORY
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
    ) as f:

        writer = csv.writer(f)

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
    ) as f:

        writer = csv.writer(f)

        writer.writerow(values)


# ============================================================
# MAIN
# ============================================================

def main():

    print()
    print("=" * 70)
    print(
        "OPTION B V9 DUAL-ATTRIBUTE ICBHI TRAINING"
    )
    print("=" * 70)

    set_seed(SEED)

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

    print()
    print(
        f"Batch size: {BATCH_SIZE}"
    )

    print(
        f"Epochs: {EPOCHS}"
    )

    print(
        f"Learning rate: "
        f"{LEARNING_RATE}"
    )

    print(
        f"Weight decay: "
        f"{WEIGHT_DECAY}"
    )

    print()
    print(
        "V9 CHANGES"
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
        f"  Label smoothing: "
        f"{LABEL_SMOOTHING}"
    )

    print(
        f"  MixUp: "
        f"{USE_MIXUP}"
    )

    print(
        f"  Augmentation probability: "
        f"{AUGMENT_PROB}"
    )

    print(
        f"  Frequency mask max: "
        f"{FREQ_MASK_MAX}"
    )

    print(
        f"  Time mask max: "
        f"{TIME_MASK_MAX}"
    )

    print(
        f"  Noise std: "
        f"{NOISE_STD}"
    )

    print()
    print(
        "Threshold search:"
    )

    print(
        f"  min={THRESHOLD_MIN}"
        f" max={THRESHOLD_MAX}"
        f" step={THRESHOLD_STEP}"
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

    model = OptionBModel().to(
        device
    )

    trainable_parameters = sum(
        parameter.numel()
        for parameter in model.parameters()
        if parameter.requires_grad
    )

    print()
    print(
        f"Trainable parameters: "
        f"{trainable_parameters:,}"
    )

    # --------------------------------------------------------
    # Weights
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
    # --------------------------------------------------------

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
    )

    # --------------------------------------------------------
    # Scheduler
    # --------------------------------------------------------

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

    (
        scaler,
        use_amp,
    ) = create_amp(
        device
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
    # Best checkpoint
    # --------------------------------------------------------

    best_score = -1.0

    best_epoch = 0

    patience_counter = 0

    best_wheeze_threshold = 0.50

    best_crackle_threshold = 0.50

    # ========================================================
    # TRAINING LOOP
    # ========================================================

    for epoch in range(
        1,
        EPOCHS + 1,
    ):

        print()
        print("=" * 70)
        print(
            f"EPOCH {epoch}/{EPOCHS}"
        )
        print("=" * 70)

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
        # First validation pass
        #
        # Get probability estimates before threshold selection.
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
        # Tune thresholds on validation only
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
        # Scheduler based on validation Macro-F1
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
        # Print
        # ----------------------------------------------------

        print()
        print("ICBHI")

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
        # Save history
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
        # Checkpoint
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
                    float(best_score),

                "wheeze_threshold":
                    float(
                        best_wheeze_threshold
                    ),

                "crackle_threshold":
                    float(
                        best_crackle_threshold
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

                    "grad_clip_norm":
                        GRAD_CLIP_NORM,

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

                    "mixup_probability":
                        MIXUP_PROB,

                    "mixup_alpha":
                        MIXUP_ALPHA,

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

                    "training_target":
                        "ICBHI dual acoustic attributes",
                },
            }

            if scaler is not None:

                checkpoint[
                    "scaler_state_dict"
                ] = scaler.state_dict()

            torch.save(
                checkpoint,
                BEST_MODEL_PATH,
            )

            print()
            print(
                "✓ BEST V9 MODEL SAVED"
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
            print("=" * 70)
            print(
                "EARLY STOPPING"
            )
            print("=" * 70)

            break

    # ========================================================
    # FINAL TEST
    # ========================================================

    print()
    print("=" * 70)
    print(
        "V9 FINAL TEST EVALUATION"
    )
    print("=" * 70)

    if not BEST_MODEL_PATH.exists():

        raise FileNotFoundError(
            "V9 best checkpoint was not created."
        )

    # Our own checkpoint is trusted and contains metadata,
    # so explicitly use weights_only=False for compatibility
    # with the current PyTorch version.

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
    # Test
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
    # Final
    # --------------------------------------------------------

    print()
    print("=" * 70)
    print(
        "V9 TRAINING COMPLETE"
    )
    print("=" * 70)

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