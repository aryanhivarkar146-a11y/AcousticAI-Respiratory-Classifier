from pathlib import Path
import csv
import random

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from option_b_dataset import build_datasets
from option_b_temporal_model import OptionBV10Model


# ============================================================
# OPTION B V10-B TEMPORAL ICBHI TRAINING
#
# PURPOSE
#
# Clean test of the temporal architecture:
#
#   CNN + BiGRU + Temporal Attention
#
# compared with:
#
#   V5 CNN + Global Average Pooling
#
# IMPORTANT:
#
#   V10-B intentionally does NOT use:
#
#       - weighted sampler
#       - class-weighted loss
#
# This removes the double class-imbalance correction that
# caused the first V10 run to strongly suppress "normal".
#
# The main experimental change remains:
#
#       TEMPORAL ARCHITECTURE
#
# ============================================================


# ============================================================
# REPRODUCIBILITY
# ============================================================

SEED = 42


# ============================================================
# TRAINING CONFIGURATION
# ============================================================

BATCH_SIZE = 32

EPOCHS = 40

LEARNING_RATE = 3e-4

WEIGHT_DECAY = 5e-4

PATIENCE = 10

NUM_WORKERS = 0

GRAD_CLIP_NORM = 1.0


# ============================================================
# AUGMENTATION
#
# Keep the same moderate augmentation used in the first
# temporal experiment.
# ============================================================

AUGMENT_PROB = 0.50

FREQ_MASK_MAX = 6

TIME_MASK_MAX = 10

NOISE_STD = 0.003

GAIN_MIN = 0.98

GAIN_MAX = 1.02


# ============================================================
# CLASS IMBALANCE
#
# IMPORTANT:
#
# Both are OFF for V10-B.
#
# This is intentional.
# ============================================================

USE_CLASS_WEIGHTS = False

USE_WEIGHTED_SAMPLER = False


# ============================================================
# LABEL SMOOTHING
# ============================================================

LABEL_SMOOTHING = 0.0


# ============================================================
# PATHS
# ============================================================

PROJECT_ROOT = Path(
    r"C:\Offline Edge-AI Acoustic model"
)

CHECKPOINT_DIR = (
    PROJECT_ROOT
    / "results"
    / "option_b"
    / "checkpoints"
)

BEST_CHECKPOINT = (
    CHECKPOINT_DIR
    / "option_b_v10b_temporal_best.pt"
)

HISTORY_PATH = (
    CHECKPOINT_DIR
    / "option_b_v10b_temporal_history.csv"
)


# ============================================================
# CLASSES
# ============================================================

CLASS_NAMES = [
    "normal",
    "wheeze",
    "crackle",
    "wheeze_crackle",
]

NUM_CLASSES = 4


# ============================================================
# DEVICE
# ============================================================

DEVICE = torch.device(
    "cuda"
    if torch.cuda.is_available()
    else "cpu"
)


# ============================================================
# SEED
# ============================================================

def set_seed(
    seed,
):

    random.seed(
        seed
    )

    np.random.seed(
        seed
    )

    torch.manual_seed(
        seed
    )

    if torch.cuda.is_available():

        torch.cuda.manual_seed_all(
            seed
        )

    torch.backends.cudnn.deterministic = True

    torch.backends.cudnn.benchmark = False


# ============================================================
# METRICS
# ============================================================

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

    if precision + recall > 0:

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


# ============================================================
# CLASSIFICATION REPORT
# ============================================================

def print_classification_metrics(
    targets,
    predictions,
):

    print()
    print(
        "PER-CLASS METRICS"
    )

    for class_id, name in enumerate(
        CLASS_NAMES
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
            f"  {name:<18}"
            f" support={support:<4}"
            f" predicted={predicted:<4}"
            f" precision={precision:.4f}"
            f" recall={recall:.4f}"
            f" F1={f1:.4f}"
        )


# ============================================================
# CONFUSION MATRIX
# ============================================================

def print_confusion_matrix(
    targets,
    predictions,
):

    matrix = np.zeros(
        (
            NUM_CLASSES,
            NUM_CLASSES,
        ),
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
        "Rows = actual"
    )

    print(
        "Columns = predicted"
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
                f"{matrix[i, j]:<18}"
            )

        print(
            row
        )


# ============================================================
# AUGMENT MEL
# ============================================================

def augment_mel(
    x,
):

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

        freq_width = random.randint(
            0,
            FREQ_MASK_MAX,
        )

        if freq_width > 0:

            start = random.randint(
                0,
                x.size(2)
                -
                freq_width,
            )

            x[
                i,
                :,
                start:
                start + freq_width,
                :
            ] = 0.0

        # ----------------------------------------------------
        # Time masking
        # ----------------------------------------------------

        time_width = random.randint(
            0,
            TIME_MASK_MAX,
        )

        if time_width > 0:

            start = random.randint(
                0,
                x.size(3)
                -
                time_width,
            )

            x[
                i,
                :,
                :,
                start:
                start + time_width
            ] = 0.0

        # ----------------------------------------------------
        # Small gain perturbation
        # ----------------------------------------------------

        gain = random.uniform(
            GAIN_MIN,
            GAIN_MAX,
        )

        x[i] *= gain

        # ----------------------------------------------------
        # Small additive noise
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
# LOAD DATASETS
# ============================================================

def load_datasets():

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

    train_dataset, _ = (
        build_datasets(
            split="train"
        )
    )

    validation_dataset, _ = (
        build_datasets(
            split="validation"
        )
    )

    test_dataset, _ = (
        build_datasets(
            split="test"
        )
    )

    print()
    print(
        f"ICBHI train: "
        f"{len(train_dataset):,}"
    )

    print(
        f"ICBHI validation: "
        f"{len(validation_dataset):,}"
    )

    print(
        f"ICBHI test: "
        f"{len(test_dataset):,}"
    )

    return (
        train_dataset,
        validation_dataset,
        test_dataset,
    )


# ============================================================
# CLASS COUNTS
#
# Reporting only.
# NOT used to weight the loss.
# ============================================================

def print_class_counts(
    dataset,
):

    labels = np.asarray(
        [
            int(
                dataset[i]["label"]
            )
            for i in range(
                len(dataset)
            )
        ],
        dtype=np.int64,
    )

    counts = np.bincount(
        labels,
        minlength=NUM_CLASSES,
    )

    print()
    print(
        "ICBHI CLASS COUNTS"
    )

    for class_id, name in enumerate(
        CLASS_NAMES
    ):

        print(
            f"{name:<18}: "
            f"{counts[class_id]}"
        )


# ============================================================
# DATALOADERS
#
# V10-B:
#
#   NO WeightedRandomSampler
#
#   Ordinary shuffle=True
#
# ============================================================

def create_dataloaders(
    train_dataset,
    validation_dataset,
    test_dataset,
):

    pin_memory = (
        DEVICE.type
        ==
        "cuda"
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=NUM_WORKERS,
        pin_memory=pin_memory,
    )

    validation_loader = DataLoader(
        validation_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=pin_memory,
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=pin_memory,
    )

    return (
        train_loader,
        validation_loader,
        test_loader,
    )


# ============================================================
# TRAIN ONE EPOCH
# ============================================================

def train_epoch(
    model,
    loader,
    optimizer,
    criterion,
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
            DEVICE,
            non_blocking=True,
        )

        labels = batch[
            "label"
        ].to(
            DEVICE,
            non_blocking=True,
        )

        # ----------------------------------------------------
        # Training-only augmentation
        # ----------------------------------------------------

        x = augment_mel(
            x
        )

        optimizer.zero_grad(
            set_to_none=True
        )

        # ----------------------------------------------------
        # Forward/backward
        # ----------------------------------------------------

        if use_amp:

            with torch.amp.autocast(
                device_type="cuda",
                dtype=torch.float16,
            ):

                logits = model(
                    x
                )

                loss = criterion(
                    logits,
                    labels,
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

            logits = model(
                x
            )

            loss = criterion(
                logits,
                labels,
            )

            loss.backward()

            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                GRAD_CLIP_NORM,
            )

            optimizer.step()

        # ----------------------------------------------------
        # Statistics
        # ----------------------------------------------------

        batch_size = x.size(
            0
        )

        total_loss += (
            loss.item()
            *
            batch_size
        )

        total_samples += (
            batch_size
        )

        predictions = torch.argmax(
            logits,
            dim=1,
        )

        targets_all.extend(
            labels
            .detach()
            .cpu()
            .numpy()
            .tolist()
        )

        predictions_all.extend(
            predictions
            .detach()
            .cpu()
            .numpy()
            .tolist()
        )

    average_loss = (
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
        average_loss,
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
    criterion,
):

    model.eval()

    total_loss = 0.0

    total_samples = 0

    targets_all = []

    predictions_all = []

    probabilities_all = []

    participants_all = []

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

        logits = model(
            x
        )

        loss = criterion(
            logits,
            labels,
        )

        batch_size = x.size(
            0
        )

        total_loss += (
            loss.item()
            *
            batch_size
        )

        total_samples += (
            batch_size
        )

        probabilities = (
            torch.softmax(
                logits,
                dim=1,
            )
        )

        predictions = torch.argmax(
            probabilities,
            dim=1,
        )

        targets_all.extend(
            labels
            .cpu()
            .numpy()
            .tolist()
        )

        predictions_all.extend(
            predictions
            .cpu()
            .numpy()
            .tolist()
        )

        probabilities_all.append(
            probabilities
            .cpu()
            .numpy()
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

        participants_all.extend(
            [
                str(
                    participant
                )
                for participant
                in participants
            ]
        )

    average_loss = (
        total_loss
        /
        max(
            total_samples,
            1,
        )
    )

    accuracy_value = accuracy(
        targets_all,
        predictions_all,
    )

    macro_f1_value = macro_f1(
        targets_all,
        predictions_all,
    )

    probabilities = np.concatenate(
        probabilities_all,
        axis=0,
    )

    return (
        average_loss,
        accuracy_value,
        macro_f1_value,
        np.asarray(
            targets_all,
            dtype=np.int64,
        ),
        np.asarray(
            predictions_all,
            dtype=np.int64,
        ),
        probabilities,
        np.asarray(
            participants_all
        ),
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
# PARTICIPANT TEST SUMMARY
# ============================================================

def print_participant_results(
    targets,
    predictions,
    participants,
):

    print()
    print(
        "V10-B PARTICIPANT TEST RESULTS"
    )

    print(
        "participant  samples  accuracy  macro_f1"
    )

    rows = []

    unique_participants = np.unique(
        participants
    )

    for participant in (
        unique_participants
    ):

        mask = (
            participants
            ==
            participant
        )

        participant_targets = (
            targets[
                mask
            ]
        )

        participant_predictions = (
            predictions[
                mask
            ]
        )

        participant_accuracy = (
            accuracy(
                participant_targets,
                participant_predictions,
            )
        )

        participant_f1 = (
            macro_f1(
                participant_targets,
                participant_predictions,
            )
        )

        rows.append(
            (
                str(
                    participant
                ),
                len(
                    participant_targets
                ),
                participant_accuracy,
                participant_f1,
            )
        )

    rows.sort(
        key=lambda x: x[3]
    )

    for (
        participant,
        samples,
        participant_accuracy,
        participant_f1,
    ) in rows:

        print(
            f"{participant:>11}"
            f"{samples:>9}"
            f"{participant_accuracy:>10.4f}"
            f"{participant_f1:>10.4f}"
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
        "OPTION B V10-B TEMPORAL ICBHI TRAINING"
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

    print()
    print(
        f"Device: {DEVICE}"
    )

    if DEVICE.type == "cuda":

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
    # Experiment declaration
    # --------------------------------------------------------

    print()
    print(
        "EXPERIMENT DESIGN"
    )

    print(
        "  Architecture:"
        " CNN + BiGRU + Temporal Attention"
    )

    print(
        "  Weighted sampler: OFF"
    )

    print(
        "  Class-weighted loss: OFF"
    )

    print(
        "  Goal:"
        " isolate temporal architecture"
    )

    # --------------------------------------------------------
    # Load data
    # --------------------------------------------------------

    (
        train_dataset,
        validation_dataset,
        test_dataset,
    ) = load_datasets()

    print_class_counts(
        train_dataset
    )

    # --------------------------------------------------------
    # Loaders
    # --------------------------------------------------------

    (
        train_loader,
        validation_loader,
        test_loader,
    ) = create_dataloaders(
        train_dataset,
        validation_dataset,
        test_dataset,
    )

    # --------------------------------------------------------
    # Model
    # --------------------------------------------------------

    print()
    print(
        "=" * 70
    )

    print(
        "CREATING V10-B TEMPORAL MODEL"
    )

    print(
        "=" * 70
    )

    model = (
        OptionBV10Model(
            num_classes=NUM_CLASSES
        )
        .to(
            DEVICE
        )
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
    # Loss
    #
    # IMPORTANT:
    #
    # No class weights.
    # --------------------------------------------------------

    criterion = nn.CrossEntropyLoss(
        label_smoothing=LABEL_SMOOTHING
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
    # Mixed precision
    # --------------------------------------------------------

    use_amp = (
        DEVICE.type
        ==
        "cuda"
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
    # Configuration
    # --------------------------------------------------------

    print()
    print(
        "Training configuration:"
    )

    print(
        f"  Batch size: "
        f"{BATCH_SIZE}"
    )

    print(
        f"  Epochs: "
        f"{EPOCHS}"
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
        f"  Weighted sampler: "
        f"{USE_WEIGHTED_SAMPLER}"
    )

    print(
        f"  Class weights: "
        f"{USE_CLASS_WEIGHTS}"
    )

    print(
        f"  Augmentation probability: "
        f"{AUGMENT_PROB}"
    )

    # --------------------------------------------------------
    # History
    # --------------------------------------------------------

    initialize_history()

    # --------------------------------------------------------
    # Best checkpoint
    # --------------------------------------------------------

    best_validation_f1 = -1.0

    best_epoch = 0

    patience_counter = 0

    # ========================================================
    # TRAINING LOOP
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
            criterion,
            scaler,
            use_amp,
        )

        # ----------------------------------------------------
        # Validation
        # ----------------------------------------------------

        (
            val_loss,
            val_accuracy,
            val_f1,
            val_targets,
            val_predictions,
            _,
            _,
        ) = evaluate(
            model,
            validation_loader,
            criterion,
        )

        # ----------------------------------------------------
        # Scheduler
        # ----------------------------------------------------

        scheduler.step(
            val_f1
        )

        current_lr = (
            optimizer
            .param_groups[
                0
            ]["lr"]
        )

        # ----------------------------------------------------
        # Print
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
            f"  Learning rate: "
            f"{current_lr:.7f}"
        )

        print_classification_metrics(
            val_targets,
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
            current_lr,
        ])

        # ----------------------------------------------------
        # Best model
        # ----------------------------------------------------

        if val_f1 > best_validation_f1:

            best_validation_f1 = val_f1

            best_epoch = epoch

            patience_counter = 0

            checkpoint = {

                "version":
                    "option_b_v10b_temporal",

                "epoch":
                    epoch,

                "model_state_dict":
                    model.state_dict(),

                "optimizer_state_dict":
                    optimizer.state_dict(),

                "best_validation_score":
                    float(
                        best_validation_f1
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

                    "class_weights":
                        False,

                    "weighted_sampler":
                        False,

                    "label_smoothing":
                        LABEL_SMOOTHING,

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

                    "architecture":
                        "CNN + BiGRU + temporal attention",

                    "num_classes":
                        NUM_CLASSES,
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
                BEST_CHECKPOINT,
            )

            print()
            print(
                "✓ BEST V10-B MODEL SAVED"
            )

            print(
                f"  Validation Macro-F1: "
                f"{best_validation_f1:.4f}"
            )

            print(
                f"  Epoch: "
                f"{best_epoch}"
            )

            print(
                f"  Path: "
                f"{BEST_CHECKPOINT}"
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
        "FINAL ICBHI V10-B TEST EVALUATION"
    )

    print(
        "=" * 70
    )

    if not BEST_CHECKPOINT.exists():

        raise FileNotFoundError(
            "V10-B checkpoint was not created:\n"
            f"{BEST_CHECKPOINT}"
        )

    # --------------------------------------------------------
    # Load best validation checkpoint
    # --------------------------------------------------------

    checkpoint = torch.load(
        BEST_CHECKPOINT,
        map_location=DEVICE,
        weights_only=False,
    )

    model.load_state_dict(
        checkpoint[
            "model_state_dict"
        ],
        strict=True,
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

    # --------------------------------------------------------
    # Final test
    # --------------------------------------------------------

    (
        test_loss,
        test_accuracy,
        test_f1,
        test_targets,
        test_predictions,
        test_probabilities,
        test_participants,
    ) = evaluate(
        model,
        test_loader,
        criterion,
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
        test_targets,
        test_predictions,
    )

    print_confusion_matrix(
        test_targets,
        test_predictions,
    )

    # --------------------------------------------------------
    # Prediction distribution
    # --------------------------------------------------------

    print()
    print(
        "TEST PREDICTION DISTRIBUTION"
    )

    for class_id, name in enumerate(
        CLASS_NAMES
    ):

        actual_count = int(
            np.sum(
                test_targets
                ==
                class_id
            )
        )

        predicted_count = int(
            np.sum(
                test_predictions
                ==
                class_id
            )
        )

        print(
            f"  {name:<18}"
            f" actual={actual_count:<4}"
            f" predicted={predicted_count:<4}"
        )

    # --------------------------------------------------------
    # Participant-level results
    # --------------------------------------------------------

    print_participant_results(
        test_targets,
        test_predictions,
        test_participants,
    )

    # --------------------------------------------------------
    # V5 comparison
    # --------------------------------------------------------

    V5_BASELINE = 0.3521

    print()
    print(
        "=" * 70
    )

    print(
        "V10-B vs V5 BASELINE"
    )

    print(
        "=" * 70
    )

    print(
        f"V5 test Macro-F1:   "
        f"{V5_BASELINE:.4f}"
    )

    print(
        f"V10-B test Macro-F1:"
        f" {test_f1:.4f}"
    )

    difference = (
        test_f1
        -
        V5_BASELINE
    )

    print(
        f"Difference: "
        f"{difference:+.4f}"
    )

    if test_f1 > V5_BASELINE:

        print()
        print(
            "✓ V10-B BEATS V5."
        )

    else:

        print()
        print(
            "V10-B DOES NOT BEAT V5 YET."
        )

    # --------------------------------------------------------
    # Final
    # --------------------------------------------------------

    print()
    print(
        "=" * 70
    )

    print(
        "V10-B TRAINING COMPLETE"
    )

    print(
        "=" * 70
    )

    print()
    print(
        "Best checkpoint:"
    )

    print(
        BEST_CHECKPOINT
    )

    print()
    print(
        "Training history:"
    )

    print(
        HISTORY_PATH
    )


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":

    main()  