from pathlib import Path
import csv
import random

import numpy as np
import pandas as pd

import torch
import torch.nn as nn
from torch.utils.data import (
    Dataset,
    DataLoader,
    WeightedRandomSampler,
)

from option_b_model import (
    AcousticBackbone,
)


# ============================================================
# COUGHVID PRETRAINING
#
# Purpose:
#
#   Learn general acoustic features from CougVID dry/wet coughs
#   and save the acoustic encoder.
#
# Later:
#
#   CougVID pretrained encoder
#            ↓
#       ICBHI fine-tuning
#            ↓
#       normal / wheeze / crackle / wheeze_crackle
# ============================================================


# ============================================================
# CONFIGURATION
# ============================================================

SEED = 42

BATCH_SIZE = 32

EPOCHS = 25

LEARNING_RATE = 1e-4

WEIGHT_DECAY = 1e-4

PATIENCE = 6

NUM_WORKERS = 0

VAL_RATIO = 0.20

GRAD_CLIP_NORM = 1.0


# ============================================================
# PATHS
# ============================================================

PROJECT_ROOT = Path(
    r"C:\Offline Edge-AI Acoustic model"
)

MANIFEST_PATH = (
    PROJECT_ROOT
    / "results"
    / "coughvid_pretraining"
    / "manifests"
    / "coughvid_pretraining_manifest.csv"
)

MEL_ROOT = (
    PROJECT_ROOT
    / "results"
    / "coughvid_pretraining"
    / "mels"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "results"
    / "coughvid_pretraining"
    / "checkpoints"
)

BEST_CHECKPOINT = (
    OUTPUT_DIR
    / "coughvid_pretrained_encoder.pt"
)

HISTORY_PATH = (
    OUTPUT_DIR
    / "coughvid_pretraining_history.csv"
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


def class_f1(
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

    if (
        precision + recall
        > 0
    ):

        return float(
            2.0
            * precision
            * recall
            /
            (
                precision
                + recall
            )
        )

    return 0.0


def macro_f1(
    targets,
    predictions,
):

    f1_dry = class_f1(
        targets,
        predictions,
        0,
    )

    f1_wet = class_f1(
        targets,
        predictions,
        1,
    )

    return (
        f1_dry
        +
        f1_wet
    ) / 2.0


# ============================================================
# COUGHVID DATASET
# ============================================================

class CougVIDPretrainDataset(
    Dataset
):

    def __init__(
        self,
        dataframe,
    ):

        self.df = (
            dataframe
            .reset_index(
                drop=True
            )
            .copy()
        )

    def __len__(self):

        return len(
            self.df
        )

    def __getitem__(
        self,
        index,
    ):

        row = self.df.iloc[
            index
        ]

        mel_path = Path(
            row["mel_path"]
        )

        if not mel_path.is_absolute():

            mel_path = (
                PROJECT_ROOT
                / mel_path
            )

        mel = np.load(
            mel_path
        )

        # ----------------------------------------------------
        # Shape
        # ----------------------------------------------------

        if mel.shape != (
            128,
            188,
        ):

            raise ValueError(
                f"Wrong Mel shape "
                f"{mel.shape}:\n"
                f"{mel_path}"
            )

        # ----------------------------------------------------
        # Float32
        # ----------------------------------------------------

        mel = mel.astype(
            np.float32,
            copy=False,
        )

        # ----------------------------------------------------
        # Safety
        # ----------------------------------------------------

        if not np.isfinite(
            mel
        ).all():

            raise ValueError(
                f"NaN/Inf found:\n"
                f"{mel_path}"
            )

        # ----------------------------------------------------
        # Per-sample normalization
        #
        # This matches the normalization style already used
        # by the current acoustic dataset pipeline.
        # ----------------------------------------------------

        mean = float(
            mel.mean()
        )

        std = float(
            mel.std()
        )

        if std < 1e-6:

            std = 1.0

        mel = (
            mel - mean
        ) / std

        # ----------------------------------------------------
        # Tensor:
        #
        # [128,188]
        #      ↓
        # [1,128,188]
        # ----------------------------------------------------

        x = torch.from_numpy(
            mel
        ).unsqueeze(
            0
        )

        label = int(
            row["label"]
        )

        return {
            "x": x,
            "label": torch.tensor(
                label,
                dtype=torch.long,
            ),
            "uuid": str(
                row["uuid"]
            ),
        }


# ============================================================
# STRATIFIED TRAIN / VALIDATION SPLIT
# ============================================================

def make_split(
    dataframe,
    val_ratio=0.20,
    seed=42,
):

    rng = np.random.default_rng(
        seed
    )

    train_indices = []
    val_indices = []

    for label in sorted(
        dataframe[
            "label"
        ].unique()
    ):

        indices = np.where(
            dataframe[
                "label"
            ].to_numpy()
            ==
            label
        )[0]

        rng.shuffle(
            indices
        )

        val_count = max(
            1,
            int(
                round(
                    len(indices)
                    *
                    val_ratio
                )
            )
        )

        val_part = indices[
            :val_count
        ]

        train_part = indices[
            val_count:
        ]

        train_indices.extend(
            train_part.tolist()
        )

        val_indices.extend(
            val_part.tolist()
        )

    train_df = dataframe.iloc[
        train_indices
    ].reset_index(
        drop=True
    )

    val_df = dataframe.iloc[
        val_indices
    ].reset_index(
        drop=True
    )

    return (
        train_df,
        val_df,
    )


# ============================================================
# PRINT DATASET DISTRIBUTION
# ============================================================

def print_distribution(
    dataframe,
    title,
):

    print()
    print(
        "=" * 70
    )

    print(title)

    print(
        "=" * 70
    )

    counts = (
        dataframe[
            "cough_label"
        ]
        .value_counts()
    )

    print(
        counts.to_string()
    )


# ============================================================
# CREATE DATA LOADERS
# ============================================================

def create_loaders(
    train_df,
    val_df,
):

    train_dataset = (
        CougVIDPretrainDataset(
            train_df
        )
    )

    val_dataset = (
        CougVIDPretrainDataset(
            val_df
        )
    )

    # --------------------------------------------------------
    # Balanced sampler
    # --------------------------------------------------------

    class_counts = (
        train_df[
            "label"
        ]
        .value_counts()
        .sort_index()
    )

    class_weights = (
        1.0
        /
        class_counts.to_numpy(
            dtype=np.float64
        )
    )

    sample_weights = (
        train_df[
            "label"
        ]
        .map(
            {
                int(i):
                float(
                    class_weights[i]
                )
                for i
                in range(
                    len(
                        class_weights
                    )
                )
            }
        )
        .to_numpy(
            dtype=np.float64
        )
    )

    sampler = (
        WeightedRandomSampler(
            weights=torch.as_tensor(
                sample_weights,
                dtype=torch.double,
            ),
            num_samples=len(
                train_df
            ),
            replacement=True,
        )
    )

    pin_memory = (
        torch.cuda.is_available()
    )

    train_loader = (
        DataLoader(
            train_dataset,
            batch_size=BATCH_SIZE,
            sampler=sampler,
            num_workers=NUM_WORKERS,
            pin_memory=pin_memory,
        )
    )

    val_loader = (
        DataLoader(
            val_dataset,
            batch_size=BATCH_SIZE,
            shuffle=False,
            num_workers=NUM_WORKERS,
            pin_memory=pin_memory,
        )
    )

    return (
        train_loader,
        val_loader,
    )


# ============================================================
# MODEL
# ============================================================

class CougVIDPretrainModel(
    nn.Module
):

    def __init__(self):

        super().__init__()

        # ----------------------------------------------------
        # EXACT SAME ACOUSTIC BACKBONE AS OPTION B
        # ----------------------------------------------------

        self.backbone = (
            AcousticBackbone()
        )

        # ----------------------------------------------------
        # SAME 192 -> 128 EMBEDDING
        # ----------------------------------------------------

        self.embedding = (
            nn.Sequential(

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
        )

        # ----------------------------------------------------
        # TEMPORARY COUGHVID HEAD
        #
        # 0 = dry
        # 1 = wet
        # ----------------------------------------------------

        self.classifier = nn.Linear(
            128,
            2,
        )

    def forward(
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

        logits = (
            self.classifier(
                embedding
            )
        )

        return logits

    def extract_encoder_state(self):

        return {
            "backbone":
                self.backbone.state_dict(),

            "embedding":
                self.embedding.state_dict(),
        }


# ============================================================
# TRAIN ONE EPOCH
# ============================================================

def train_epoch(
    model,
    loader,
    optimizer,
    criterion,
    device,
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

            logits = model(x)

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
# VALIDATION
# ============================================================

@torch.no_grad()
def evaluate(
    model,
    loader,
    criterion,
    device,
):

    model.eval()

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

        logits = model(x)

        loss = criterion(
            logits,
            labels,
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

        predictions = torch.argmax(
            logits,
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

    average_loss = (
        total_loss
        /
        max(
            total_samples,
            1,
        )
    )

    val_accuracy = accuracy(
        targets_all,
        predictions_all,
    )

    val_f1 = macro_f1(
        targets_all,
        predictions_all,
    )

    return (
        average_loss,
        val_accuracy,
        val_f1,
    )


# ============================================================
# SAVE HISTORY HEADER
# ============================================================

def initialize_history():

    OUTPUT_DIR.mkdir(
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


# ============================================================
# MAIN
# ============================================================

def main():

    print()
    print(
        "=" * 70
    )

    print(
        "COUGHVID ACOUSTIC PRETRAINING"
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

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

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
    # Check manifest
    # --------------------------------------------------------

    if not MANIFEST_PATH.exists():

        raise FileNotFoundError(
            f"CougVID manifest not found:\n"
            f"{MANIFEST_PATH}"
        )

    # --------------------------------------------------------
    # Load manifest
    # --------------------------------------------------------

    print()
    print(
        "Loading CougVID manifest..."
    )

    dataframe = pd.read_csv(
        MANIFEST_PATH
    )

    required_columns = {
        "uuid",
        "mel_path",
        "cough_label",
        "label",
    }

    missing_columns = (
        required_columns
        -
        set(
            dataframe.columns
        )
    )

    if missing_columns:

        raise ValueError(
            "Missing required "
            f"columns: "
            f"{missing_columns}"
        )

    # --------------------------------------------------------
    # Verify labels
    # --------------------------------------------------------

    allowed_labels = {
        "dry",
        "wet",
    }

    actual_labels = set(
        dataframe[
            "cough_label"
        ]
        .dropna()
        .astype(str)
        .str.lower()
        .unique()
    )

    if not actual_labels.issubset(
        allowed_labels
    ):

        raise ValueError(
            "Unexpected cough labels: "
            f"{actual_labels}"
        )

    print(
        f"Total records: "
        f"{len(dataframe):,}"
    )

    print()
    print(
        "Full dataset distribution:"
    )

    print(
        dataframe[
            "cough_label"
        ]
        .value_counts()
        .to_string()
    )

    # --------------------------------------------------------
    # Normalize manifest paths
    # --------------------------------------------------------

    dataframe[
        "mel_path"
    ] = dataframe[
        "mel_path"
    ].astype(str)

    # --------------------------------------------------------
    # Verify Mel files before training
    # --------------------------------------------------------

    print()
    print(
        "Checking Mel files..."
    )

    missing_mels = 0
    wrong_mels = 0

    for path_string in dataframe[
        "mel_path"
    ]:

        path = Path(
            path_string
        )

        if not path.is_absolute():

            path = (
                PROJECT_ROOT
                / path
            )

        if not path.exists():

            missing_mels += 1
            continue

        # Only check shape here.
        # Full data is checked during loading.

        try:

            mel = np.load(
                path,
                mmap_mode="r"
            )

            if mel.shape != (
                128,
                188,
            ):

                wrong_mels += 1

        except Exception:

            wrong_mels += 1

    print(
        f"Missing Mel files: "
        f"{missing_mels}"
    )

    print(
        f"Wrong/corrupt Mel files: "
        f"{wrong_mels}"
    )

    if (
        missing_mels > 0
        or
        wrong_mels > 0
    ):

        raise RuntimeError(
            "Mel validation failed."
        )

    # --------------------------------------------------------
    # Train / validation split
    # --------------------------------------------------------

    (
        train_df,
        val_df,
    ) = make_split(
        dataframe,
        val_ratio=VAL_RATIO,
        seed=SEED,
    )

    print()
    print(
        "=" * 70
    )

    print(
        "COUGHVID TRAIN / VALIDATION SPLIT"
    )

    print(
        "=" * 70
    )

    print(
        f"Train: "
        f"{len(train_df):,}"
    )

    print(
        f"Validation: "
        f"{len(val_df):,}"
    )

    print_distribution(
        train_df,
        "TRAIN LABEL DISTRIBUTION",
    )

    print_distribution(
        val_df,
        "VALIDATION LABEL DISTRIBUTION",
    )

    # --------------------------------------------------------
    # Data loaders
    # --------------------------------------------------------

    (
        train_loader,
        val_loader,
    ) = create_loaders(
        train_df,
        val_df,
    )

    # --------------------------------------------------------
    # Model
    # --------------------------------------------------------

    print()
    print(
        "=" * 70
    )

    print(
        "CREATING PRETRAINING MODEL"
    )

    print(
        "=" * 70
    )

    model = (
        CougVIDPretrainModel()
        .to(device)
    )

    total_parameters = sum(
        p.numel()
        for p in model.parameters()
    )

    trainable_parameters = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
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
    # --------------------------------------------------------

    criterion = (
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
            min_lr=1e-6,
        )
    )

    # --------------------------------------------------------
    # Mixed precision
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
    # Output
    # --------------------------------------------------------

    initialize_history()

    # --------------------------------------------------------
    # Training state
    # --------------------------------------------------------

    best_val_f1 = -1.0

    best_epoch = 0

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
            criterion,
            device,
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
        ) = evaluate(
            model,
            val_loader,
            criterion,
            device,
        )

        # ----------------------------------------------------
        # Scheduler
        # ----------------------------------------------------

        scheduler.step(
            val_f1
        )

        current_lr = (
            optimizer
            .param_groups[0]
            ["lr"]
        )

        # ----------------------------------------------------
        # Print
        # ----------------------------------------------------

        print()

        print(
            "COUGHVID"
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

        # ----------------------------------------------------
        # History
        # ----------------------------------------------------

        with open(
            HISTORY_PATH,
            "a",
            newline="",
        ) as file:

            writer = csv.writer(
                file
            )

            writer.writerow([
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
        # Best encoder
        # ----------------------------------------------------

        if val_f1 > best_val_f1:

            best_val_f1 = val_f1

            best_epoch = epoch

            patience_counter = 0

            checkpoint = {

                "version":
                    "coughvid_pretrained_encoder_v1",

                "epoch":
                    epoch,

                "best_validation_macro_f1":
                    float(
                        best_val_f1
                    ),

                "model_state_dict":
                    model.state_dict(),

                "encoder_state_dict":
                    model.extract_encoder_state(),

                "optimizer_state_dict":
                    optimizer.state_dict(),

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

                    "val_ratio":
                        VAL_RATIO,

                    "num_classes":
                        2,

                    "labels": {
                        "dry": 0,
                        "wet": 1,
                    },

                    "mel_shape": [
                        128,
                        188,
                    ],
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
                "✓ BEST COUGHVID ENCODER SAVED"
            )

            print(
                f"  Validation Macro-F1: "
                f"{best_val_f1:.4f}"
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
    # FINAL
    # ========================================================

    print()
    print(
        "=" * 70
    )

    print(
        "COUGHVID PRETRAINING COMPLETE"
    )

    print(
        "=" * 70
    )

    print()
    print(
        f"Best epoch: "
        f"{best_epoch}"
    )

    print(
        f"Best validation Macro-F1: "
        f"{best_val_f1:.4f}"
    )

    print()
    print(
        "Pretrained encoder:"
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