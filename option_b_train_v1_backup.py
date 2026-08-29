from pathlib import Path
import random

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from option_b_dataset import build_datasets
from option_b_model import OptionBModel


# ============================================================
# CONFIGURATION
# ============================================================

SEED = 42

BATCH_SIZE = 32
EPOCHS = 30

LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-4

NUM_WORKERS = 0

PATIENCE = 6

CHECKPOINT_DIR = Path(
    r".\results\option_b\checkpoints"
)

BEST_MODEL_PATH = (
    CHECKPOINT_DIR
    / "option_b_best.pt"
)


# ============================================================
# REPRODUCIBILITY
# ============================================================

def set_seed(seed):

    random.seed(seed)

    np.random.seed(seed)

    torch.manual_seed(seed)

    if torch.cuda.is_available():

        torch.cuda.manual_seed_all(
            seed
        )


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
# MACRO F1
# ============================================================

def macro_f1(
    targets,
    predictions,
    num_classes,
):

    f1_scores = []

    targets = np.asarray(
        targets
    )

    predictions = np.asarray(
        predictions
    )

    for class_id in range(
        num_classes
    ):

        tp = np.sum(
            (targets == class_id)
            & (predictions == class_id)
        )

        fp = np.sum(
            (targets != class_id)
            & (predictions == class_id)
        )

        fn = np.sum(
            (targets == class_id)
            & (predictions != class_id)
        )

        if (
            tp == 0
            and fp == 0
            and fn == 0
        ):

            continue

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
        ) == 0:

            f1 = 0.0

        else:

            f1 = (
                2
                * precision
                * recall
                / (precision + recall)
            )

        f1_scores.append(
            f1
        )

    if not f1_scores:

        return 0.0

    return float(
        np.mean(
            f1_scores
        )
    )


# ============================================================
# ACCURACY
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


# ============================================================
# CREATE DATALOADERS
# ============================================================

def create_loaders():

    print()
    print(
        "=" * 70
    )

    print(
        "LOADING DATASETS"
    )

    print(
        "=" * 70
    )


    # --------------------------------------------------------
    # Train
    # --------------------------------------------------------

    icbhi_train, coswara_train = (
        build_datasets(
            split="train"
        )
    )


    # --------------------------------------------------------
    # Validation
    # --------------------------------------------------------

    icbhi_validation, coswara_validation = (
        build_datasets(
            split="validation"
        )
    )


    # --------------------------------------------------------
    # Test
    # --------------------------------------------------------

    icbhi_test, coswara_test = (
        build_datasets(
            split="test"
        )
    )


    # --------------------------------------------------------
    # DataLoaders
    # --------------------------------------------------------

    icbhi_train_loader = DataLoader(
        icbhi_train,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=NUM_WORKERS,
        pin_memory=torch.cuda.is_available(),
    )


    coswara_train_loader = DataLoader(
        coswara_train,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=NUM_WORKERS,
        pin_memory=torch.cuda.is_available(),
    )


    icbhi_validation_loader = DataLoader(
        icbhi_validation,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=torch.cuda.is_available(),
    )


    coswara_validation_loader = DataLoader(
        coswara_validation,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=torch.cuda.is_available(),
    )


    icbhi_test_loader = DataLoader(
        icbhi_test,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=torch.cuda.is_available(),
    )


    coswara_test_loader = DataLoader(
        coswara_test,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=torch.cuda.is_available(),
    )


    print()
    print(
        f"ICBHI train: "
        f"{len(icbhi_train):,}"
    )

    print(
        f"Coswara train: "
        f"{len(coswara_train):,}"
    )

    print(
        f"ICBHI validation: "
        f"{len(icbhi_validation):,}"
    )

    print(
        f"Coswara validation: "
        f"{len(coswara_validation):,}"
    )

    print(
        f"ICBHI test: "
        f"{len(icbhi_test):,}"
    )

    print(
        f"Coswara test: "
        f"{len(coswara_test):,}"
    )


    return (
        icbhi_train_loader,
        coswara_train_loader,
        icbhi_validation_loader,
        coswara_validation_loader,
        icbhi_test_loader,
        coswara_test_loader,
    )


# ============================================================
# TRAIN ONE TASK
# ============================================================

def train_task(
    model,
    loader,
    optimizer,
    criterion,
    task,
    device,
):

    model.train()

    total_loss = 0.0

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


        optimizer.zero_grad(
            set_to_none=True
        )


        logits = model(
            x,
            task=task,
        )


        loss = criterion(
            logits,
            labels,
        )


        loss.backward()


        optimizer.step()


        total_loss += (
            loss.item()
            * x.size(0)
        )


        predictions = (
            torch.argmax(
                logits,
                dim=1,
            )
        )


        targets_all.extend(
            labels.detach()
            .cpu()
            .numpy()
            .tolist()
        )

        predictions_all.extend(
            predictions.detach()
            .cpu()
            .numpy()
            .tolist()
        )


    average_loss = (
        total_loss
        / len(loader.dataset)
    )


    num_classes = (
        4
        if task == "icbhi"
        else 2
    )


    acc = accuracy(
        targets_all,
        predictions_all,
    )


    f1 = macro_f1(
        targets_all,
        predictions_all,
        num_classes,
    )


    return (
        average_loss,
        acc,
        f1,
    )


# ============================================================
# EVALUATION
# ============================================================

@torch.no_grad()
def evaluate_task(
    model,
    loader,
    criterion,
    task,
    device,
):

    model.eval()

    total_loss = 0.0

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


        logits = model(
            x,
            task=task,
        )


        loss = criterion(
            logits,
            labels,
        )


        total_loss += (
            loss.item()
            * x.size(0)
        )


        predictions = (
            torch.argmax(
                logits,
                dim=1,
            )
        )


        targets_all.extend(
            labels.cpu()
            .numpy()
            .tolist()
        )

        predictions_all.extend(
            predictions.cpu()
            .numpy()
            .tolist()
        )


    average_loss = (
        total_loss
        / len(loader.dataset)
    )


    num_classes = (
        4
        if task == "icbhi"
        else 2
    )


    acc = accuracy(
        targets_all,
        predictions_all,
    )


    f1 = macro_f1(
        targets_all,
        predictions_all,
        num_classes,
    )


    return (
        average_loss,
        acc,
        f1,
    )


# ============================================================
# MAIN TRAINING
# ============================================================

def main():

    print()
    print(
        "=" * 70
    )

    print(
        "OPTION B MULTI-TASK TRAINING"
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


    # --------------------------------------------------------
    # Create checkpoint directory
    # --------------------------------------------------------

    CHECKPOINT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )


    # --------------------------------------------------------
    # Load data
    # --------------------------------------------------------

    (
        icbhi_train_loader,
        coswara_train_loader,
        icbhi_validation_loader,
        coswara_validation_loader,
        icbhi_test_loader,
        coswara_test_loader,
    ) = create_loaders()


    # --------------------------------------------------------
    # Model
    # --------------------------------------------------------

    model = OptionBModel()

    model = model.to(
        device
    )


    print()
    print(
        f"Trainable parameters: "
        f"{sum(p.numel() for p in model.parameters() if p.requires_grad):,}"
    )


    # --------------------------------------------------------
    # Loss functions
    # --------------------------------------------------------

    icbhi_criterion = (
        nn.CrossEntropyLoss()
    )

    coswara_criterion = (
        nn.CrossEntropyLoss()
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
            patience=2,
        )
    )


    # --------------------------------------------------------
    # Training bookkeeping
    # --------------------------------------------------------

    best_score = -np.inf

    epochs_without_improvement = 0


    # --------------------------------------------------------
    # Training loop
    # --------------------------------------------------------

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
        # Train ICBHI
        # ----------------------------------------------------

        icbhi_train_loss, icbhi_train_acc, icbhi_train_f1 = (
            train_task(
                model,
                icbhi_train_loader,
                optimizer,
                icbhi_criterion,
                "icbhi",
                device,
            )
        )


        # ----------------------------------------------------
        # Train Coswara
        # ----------------------------------------------------

        coswara_train_loss, coswara_train_acc, coswara_train_f1 = (
            train_task(
                model,
                coswara_train_loader,
                optimizer,
                coswara_criterion,
                "coswara",
                device,
            )
        )


        # ----------------------------------------------------
        # Validation ICBHI
        # ----------------------------------------------------

        icbhi_val_loss, icbhi_val_acc, icbhi_val_f1 = (
            evaluate_task(
                model,
                icbhi_validation_loader,
                icbhi_criterion,
                "icbhi",
                device,
            )
        )


        # ----------------------------------------------------
        # Validation Coswara
        # ----------------------------------------------------

        coswara_val_loss, coswara_val_acc, coswara_val_f1 = (
            evaluate_task(
                model,
                coswara_validation_loader,
                coswara_criterion,
                "coswara",
                device,
            )
        )


        # ----------------------------------------------------
        # Combined validation score
        #
        # Equal importance to both datasets.
        # ----------------------------------------------------

        validation_score = (
            icbhi_val_f1
            + coswara_val_f1
        ) / 2.0


        # ----------------------------------------------------
        # Scheduler
        # ----------------------------------------------------

        scheduler.step(
            validation_score
        )


        # ----------------------------------------------------
        # Print metrics
        # ----------------------------------------------------

        print()

        print(
            "ICBHI"
        )

        print(
            f"  Train loss: "
            f"{icbhi_train_loss:.4f}"
        )

        print(
            f"  Train accuracy: "
            f"{icbhi_train_acc:.4f}"
        )

        print(
            f"  Train macro-F1: "
            f"{icbhi_train_f1:.4f}"
        )

        print(
            f"  Val loss: "
            f"{icbhi_val_loss:.4f}"
        )

        print(
            f"  Val accuracy: "
            f"{icbhi_val_acc:.4f}"
        )

        print(
            f"  Val macro-F1: "
            f"{icbhi_val_f1:.4f}"
        )


        print()

        print(
            "COSWARA"
        )

        print(
            f"  Train loss: "
            f"{coswara_train_loss:.4f}"
        )

        print(
            f"  Train accuracy: "
            f"{coswara_train_acc:.4f}"
        )

        print(
            f"  Train macro-F1: "
            f"{coswara_train_f1:.4f}"
        )

        print(
            f"  Val loss: "
            f"{coswara_val_loss:.4f}"
        )

        print(
            f"  Val accuracy: "
            f"{coswara_val_acc:.4f}"
        )

        print(
            f"  Val macro-F1: "
            f"{coswara_val_f1:.4f}"
        )


        print()

        print(
            f"Combined validation "
            f"macro-F1: "
            f"{validation_score:.4f}"
        )


        # ----------------------------------------------------
        # Current learning rate
        # ----------------------------------------------------

        current_lr = (
            optimizer.param_groups[0][
                "lr"
            ]
        )

        print(
            f"Learning rate: "
            f"{current_lr:.7f}"
        )


        # ----------------------------------------------------
        # Save best model
        # ----------------------------------------------------

        if (
            validation_score
            > best_score
        ):

            best_score = (
                validation_score
            )

            epochs_without_improvement = 0


            checkpoint = {

                "epoch":
                    epoch,

                "model_state_dict":
                    model.state_dict(),

                "optimizer_state_dict":
                    optimizer.state_dict(),

                "best_validation_score":
                    best_score,

                "icbhi_val_f1":
                    icbhi_val_f1,

                "coswara_val_f1":
                    coswara_val_f1,

                "config": {

                    "batch_size":
                        BATCH_SIZE,

                    "learning_rate":
                        LEARNING_RATE,

                    "weight_decay":
                        WEIGHT_DECAY,

                    "seed":
                        SEED,

                },

            }


            torch.save(
                checkpoint,
                BEST_MODEL_PATH,
            )


            print()

            print(
                "✓ BEST MODEL SAVED"
            )

            print(
                f"  Score: "
                f"{best_score:.4f}"
            )

            print(
                f"  Path: "
                f"{BEST_MODEL_PATH}"
            )


        else:

            epochs_without_improvement += 1

            print()

            print(
                "No improvement."
            )

            print(
                f"Patience: "
                f"{epochs_without_improvement}/"
                f"{PATIENCE}"
            )


        # ----------------------------------------------------
        # Early stopping
        # ----------------------------------------------------

        if (
            epochs_without_improvement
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
        "FINAL TEST EVALUATION"
    )

    print(
        "=" * 70
    )


    # --------------------------------------------------------
    # Load best model
    # --------------------------------------------------------

    if not BEST_MODEL_PATH.exists():

        raise FileNotFoundError(
            "Best model checkpoint "
            "was not created."
        )


    checkpoint = torch.load(
        BEST_MODEL_PATH,
        map_location=device,
    )


    model.load_state_dict(
        checkpoint[
            "model_state_dict"
        ]
    )


    # --------------------------------------------------------
    # ICBHI test
    # --------------------------------------------------------

    icbhi_test_loss, icbhi_test_acc, icbhi_test_f1 = (
        evaluate_task(
            model,
            icbhi_test_loader,
            icbhi_criterion,
            "icbhi",
            device,
        )
    )


    # --------------------------------------------------------
    # Coswara test
    # --------------------------------------------------------

    coswara_test_loss, coswara_test_acc, coswara_test_f1 = (
        evaluate_task(
            model,
            coswara_test_loader,
            coswara_criterion,
            "coswara",
            device,
        )
    )


    final_score = (
        icbhi_test_f1
        + coswara_test_f1
    ) / 2.0


    print()

    print(
        "ICBHI TEST"
    )

    print(
        f"  Loss: "
        f"{icbhi_test_loss:.4f}"
    )

    print(
        f"  Accuracy: "
        f"{icbhi_test_acc:.4f}"
    )

    print(
        f"  Macro-F1: "
        f"{icbhi_test_f1:.4f}"
    )


    print()

    print(
        "COSWARA TEST"
    )

    print(
        f"  Loss: "
        f"{coswara_test_loss:.4f}"
    )

    print(
        f"  Accuracy: "
        f"{coswara_test_acc:.4f}"
    )

    print(
        f"  Macro-F1: "
        f"{coswara_test_f1:.4f}"
    )


    print()

    print(
        f"Combined test macro-F1: "
        f"{final_score:.4f}"
    )


    print()
    print(
        "=" * 70
    )

    print(
        "TRAINING COMPLETE"
    )

    print(
        "=" * 70
    )

    print()
    print(
        f"Best checkpoint:"
    )

    print(
        BEST_MODEL_PATH
    )


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":

    main()