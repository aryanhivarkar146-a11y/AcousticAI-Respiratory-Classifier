"""
recover_v5_thresholds.py
========================

Inspects the V5 checkpoint, reconstructs the correct model architecture,
runs the ICBHI validation set, and produces v5_config.json.

KEY FINDINGS FROM CHECKPOINT INSPECTION
----------------------------------------
V5 architecture is NOT the same as option_b_model.py (V8+).

V5 uses:
  - BatchNorm (not GroupNorm)
  - icbhi_head: Linear(128 → 4)   4-class direct softmax
  - coswara_head: Linear(128 → 2) 2-class softmax
  - ConvBlock wraps ops under a 'block' Sequential (Conv + BN)

Because V5 is a direct 4-class model, NO threshold search is needed.
Inference is simply: argmax(softmax(icbhi_head(embedding))).

This script:
  1. Defines the V5-compatible model class inline.
  2. Loads option_b_v5_best.pt.
  3. Runs ICBHI validation set.
  4. Computes per-class and macro-F1.
  5. Saves v5_config.json.

DO NOT MODIFY option_b_v5_best.pt.
DO NOT CHANGE PREPROCESSING CONSTANTS.
"""

from pathlib import Path
import json
import sys

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader


# ============================================================
# PATHS
# ============================================================

CHECKPOINT_PATH = Path(
    r".\results\option_b\checkpoints\option_b_v5_best.pt"
)

OUTPUT_PATH = Path(
    r".\results\option_b\v5_config.json"
)

BATCH_SIZE  = 64
NUM_WORKERS = 0

CLASS_NAMES = [
    "normal",
    "wheeze",
    "crackle",
    "wheeze_crackle",
]

# ============================================================
# PREPROCESSING CONSTANTS
# Locked from prepare_icbhi_mels.py.
# ============================================================

PREPROCESSING = {
    "sample_rate":     16000,
    "target_seconds":  3.0,
    "target_samples":  48000,
    "n_fft":           1024,
    "hop_length":      256,
    "n_mels":          128,
    "fmin":            20,
    "fmax":            8000,
    "power":           2.0,
    "db_ref":          "np.max",
    "normalization":   "per_sample_zscore",
    "output_shape":    [128, 188],
    "tensor_shape":    [1, 128, 188],
}

# ============================================================
# DEVICE
# ============================================================

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# ============================================================
# V5 MODEL ARCHITECTURE
# Reconstructed from checkpoint state_dict keys/shapes.
#
# Differences from option_b_model.py (V8+):
#   - ConvBlock uses BatchNorm (not GroupNorm)
#   - ops stored under block.0 (conv) and block.1 (BN)
#   - icbhi_head: Linear(128 → 4)   direct 4-class
#   - coswara_head: Linear(128 → 2) (not used for ICBHI inference)
#   - No wheeze_head / crackle_head
# ============================================================

class V5ConvBlock(nn.Module):
    """
    ConvBlock as saved in V5 checkpoint.
    State dict keys: block.0.weight, block.1.{weight,bias,running_mean,...}
    """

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
            nn.BatchNorm2d(out_channels),
        )

        self.activation = nn.ReLU(inplace=True)

    def forward(self, x):
        x = self.block(x)
        x = self.activation(x)
        return x


class V5AcousticBackbone(nn.Module):

    def __init__(self):
        super().__init__()

        self.features = nn.Sequential(
            V5ConvBlock(1,   16,  stride=2),
            V5ConvBlock(16,  32,  stride=2),
            V5ConvBlock(32,  64,  stride=2),
            V5ConvBlock(64,  128, stride=2),
            V5ConvBlock(128, 192, stride=2),
        )

        self.pool = nn.AdaptiveAvgPool2d((1, 1))

    def forward(self, x):
        x = self.features(x)
        x = self.pool(x)
        x = torch.flatten(x, start_dim=1)
        return x


class V5Model(nn.Module):
    """
    V5 model matching option_b_v5_best.pt exactly.

    Output for ICBHI:
        icbhi_head → [B, 4] logits → argmax for prediction
        softmax for class probabilities

    coswara_head is present in the checkpoint but unused at inference time.
    """

    def __init__(self):
        super().__init__()

        self.backbone = V5AcousticBackbone()

        self.embedding = nn.Sequential(
            nn.Linear(192, 128),
            nn.ReLU(inplace=True),
        )

        # 4-class direct ICBHI head
        self.icbhi_head = nn.Linear(128, 4)

        # 2-class Coswara head (loaded but not used for ICBHI)
        self.coswara_head = nn.Linear(128, 2)

    def forward(self, x):
        """Returns ICBHI logits [B, 4]."""
        features  = self.backbone(x)
        embedding = self.embedding(features)
        return self.icbhi_head(embedding)

    def get_probabilities(self, x):
        """Returns ICBHI class probabilities [B, 4] via softmax."""
        logits = self.forward(x)
        return torch.softmax(logits, dim=1)


# ============================================================
# METRICS
# ============================================================

def macro_f1(targets, predictions, num_classes=4):
    targets     = np.asarray(targets)
    predictions = np.asarray(predictions)
    scores = []

    for class_id in range(num_classes):
        tp = int(np.sum((targets == class_id) & (predictions == class_id)))
        fp = int(np.sum((targets != class_id) & (predictions == class_id)))
        fn = int(np.sum((targets == class_id) & (predictions != class_id)))

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall    = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (
            2.0 * precision * recall / (precision + recall)
            if (precision + recall) > 0 else 0.0
        )
        scores.append(f1)

    return float(np.mean(scores))


def per_class_metrics(targets, predictions):
    targets     = np.asarray(targets)
    predictions = np.asarray(predictions)
    results = []

    for class_id, name in enumerate(CLASS_NAMES):
        tp      = int(np.sum((targets == class_id) & (predictions == class_id)))
        fp      = int(np.sum((targets != class_id) & (predictions == class_id)))
        fn      = int(np.sum((targets == class_id) & (predictions != class_id)))
        support = int(np.sum(targets == class_id))

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall    = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (
            2.0 * precision * recall / (precision + recall)
            if (precision + recall) > 0 else 0.0
        )

        results.append({
            "class":     name,
            "precision": round(precision, 6),
            "recall":    round(recall,    6),
            "f1":        round(f1,        6),
            "support":   support,
        })

    return results


# ============================================================
# IMPORTS FROM ML PIPELINE
# ============================================================

try:
    from option_b_dataset import build_datasets
except ImportError as e:
    print(
        f"ERROR: Could not import dataset module.\n"
        f"Run this script from the project root.\n"
        f"Details: {e}"
    )
    sys.exit(1)


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 70)
    print("V5 THRESHOLD RECOVERY")
    print("=" * 70)
    print()
    print(f"Device:     {DEVICE}")
    print(f"Checkpoint: {CHECKPOINT_PATH}")

    if not CHECKPOINT_PATH.exists():
        print(f"\nERROR: Checkpoint not found: {CHECKPOINT_PATH}")
        sys.exit(1)

    ckpt_size_mb = CHECKPOINT_PATH.stat().st_size / (1024 ** 2)
    print(f"Checkpoint size: {ckpt_size_mb:.2f} MB")


    # --------------------------------------------------------
    # Load checkpoint metadata first
    # --------------------------------------------------------

    print()
    print("=" * 70)
    print("CHECKPOINT METADATA")
    print("=" * 70)

    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location=DEVICE,
        weights_only=False,
    )

    saved_epoch      = checkpoint.get("epoch", "unknown")
    saved_val_score  = checkpoint.get("best_validation_score", "unknown")
    saved_icbhi_f1   = checkpoint.get("icbhi_val_f1", "unknown")
    saved_config     = checkpoint.get("config", {})

    print(f"  Saved epoch:          {saved_epoch}")
    print(f"  Saved val score:      {saved_val_score}")
    print(f"  Saved ICBHI val F1:   {saved_icbhi_f1}")
    print(f"  Training strategy:    {saved_config.get('training_strategy','?')}")
    print(f"  Label smoothing:      {saved_config.get('label_smoothing','?')}")
    print(f"  ICBHI val weight:     {saved_config.get('icbhi_validation_weight','?')}")


    # --------------------------------------------------------
    # Build V5-compatible model and load weights
    # --------------------------------------------------------

    print()
    print("=" * 70)
    print("LOADING V5 MODEL")
    print("=" * 70)
    print()
    print("NOTE: V5 uses BatchNorm + icbhi_head (4-class direct softmax).")
    print("      This is different from option_b_model.py (V8+ GroupNorm dual-binary).")

    model = V5Model()

    model.load_state_dict(checkpoint["model_state_dict"])
    model = model.to(DEVICE)
    model.eval()

    total_params = sum(p.numel() for p in model.parameters())
    print(f"\nModel parameters: {total_params:,}")
    print("Weights loaded successfully.")


    # --------------------------------------------------------
    # Verify architecture matches expectation
    # --------------------------------------------------------

    with torch.no_grad():
        dummy = torch.zeros(1, 1, 128, 188, device=DEVICE)
        out   = model(dummy)
        assert out.shape == (1, 4), f"Unexpected output shape: {out.shape}"
    print(f"Architecture verified: input [1,1,128,188] -> output [1,4] [OK]")


    # --------------------------------------------------------
    # Load ICBHI validation set
    # --------------------------------------------------------

    print()
    print("=" * 70)
    print("LOADING ICBHI VALIDATION SET")
    print("=" * 70)

    icbhi_val, _ = build_datasets(split="validation")
    print(f"Validation samples: {len(icbhi_val):,}")

    loader = DataLoader(
        icbhi_val,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=(DEVICE.type == "cuda"),
    )


    # --------------------------------------------------------
    # Run inference
    # --------------------------------------------------------

    print()
    print("=" * 70)
    print("RUNNING INFERENCE ON VALIDATION SET")
    print("=" * 70)

    all_probs       = []
    all_predictions = []
    all_labels      = []

    with torch.no_grad():

        for batch_idx, batch in enumerate(loader):

            x      = batch["x"].to(DEVICE, non_blocking=True)
            labels = batch["label"]

            probs = model.get_probabilities(x).cpu()
            preds = torch.argmax(probs, dim=1)

            all_probs.append(probs)
            all_predictions.extend(preds.numpy().tolist())
            all_labels.extend(labels.numpy().tolist())

            if (batch_idx + 1) % 3 == 0 or (batch_idx + 1) == len(loader):
                n = (batch_idx + 1) * BATCH_SIZE
                print(f"  Batch {batch_idx + 1}/{len(loader)}  (~{min(n, len(icbhi_val))} samples)", end="\r")

    print()

    all_probs = torch.cat(all_probs, dim=0)   # [N, 4]
    labels_arr = np.asarray(all_labels)
    preds_arr  = np.asarray(all_predictions)

    print(f"Total samples processed: {len(all_labels):,}")
    print(f"Probability tensor shape: {tuple(all_probs.shape)}")


    # --------------------------------------------------------
    # Label distribution
    # --------------------------------------------------------

    print()
    print("Validation label distribution:")
    for class_id, name in enumerate(CLASS_NAMES):
        count = int(np.sum(labels_arr == class_id))
        print(f"  {name:<18} {count}")


    # --------------------------------------------------------
    # Metrics
    # --------------------------------------------------------

    print()
    print("=" * 70)
    print("V5 VALIDATION METRICS  (argmax, no threshold needed)")
    print("=" * 70)

    val_macro_f1 = macro_f1(all_labels, all_predictions)
    accuracy     = float(np.mean(labels_arr == preds_arr))
    metrics      = per_class_metrics(all_labels, all_predictions)

    print(f"\nMacro-F1:  {val_macro_f1:.4f}")
    print(f"Accuracy:  {accuracy:.4f}")
    print()
    print(f"  {'Class':<18} {'Precision':>10} {'Recall':>8} {'F1':>8} {'Support':>8}")
    print("  " + "-" * 54)
    for m in metrics:
        print(
            f"  {m['class']:<18} "
            f"{m['precision']:>10.4f} "
            f"{m['recall']:>8.4f} "
            f"{m['f1']:>8.4f} "
            f"{m['support']:>8}"
        )

    print()
    print("Prediction distribution:")
    for class_id, name in enumerate(CLASS_NAMES):
        predicted = int(np.sum(preds_arr == class_id))
        actual    = int(np.sum(labels_arr == class_id))
        print(f"  {name:<18} actual={actual:<5}  predicted={predicted:<5}")


    # --------------------------------------------------------
    # Mean class probabilities (useful for calibration check)
    # --------------------------------------------------------

    print()
    print("Mean predicted probability per class:")
    mean_probs = all_probs.mean(dim=0).numpy()
    for i, (name, p) in enumerate(zip(CLASS_NAMES, mean_probs)):
        print(f"  {name:<18} {p:.4f}")


    # --------------------------------------------------------
    # Build v5_config.json
    # --------------------------------------------------------

    output = {
        "model": {
            "checkpoint":            str(CHECKPOINT_PATH.resolve()),
            "checkpoint_size_bytes": CHECKPOINT_PATH.stat().st_size,
            "version":               "v5",
            "architecture":          "V5Model",
            "output_type":           "4class_direct_softmax",
            "classes":               CLASS_NAMES,
            "parameters":            total_params,
            "norm_type":             "BatchNorm2d",
            "heads": {
                "icbhi_head":    "Linear(128, 4)",
                "coswara_head":  "Linear(128, 2)",
            },
            "epoch":                 saved_epoch,
            "saved_val_score":       saved_val_score,
            "saved_icbhi_val_f1":    saved_icbhi_f1,
            "training_config":       saved_config,
        },

        "inference": {
            "method":        "argmax_softmax",
            "threshold":     None,
            "note": (
                "V5 is a direct 4-class softmax model. "
                "No binary threshold search is needed. "
                "Prediction = argmax(softmax(icbhi_head(embedding))). "
                "Confidence = max(softmax probabilities)."
            ),
        },

        "validation_metrics": {
            "macro_f1":  round(val_macro_f1, 6),
            "accuracy":  round(accuracy,     6),
            "n_samples": len(all_labels),
            "per_class": metrics,
        },

        "preprocessing": PREPROCESSING,

        "architecture_note": (
            "V5 checkpoint uses BatchNorm2d and a direct 4-class icbhi_head. "
            "option_b_model.py defines the V8+ architecture (GroupNorm, "
            "dual binary wheeze/crackle heads). These are NOT compatible. "
            "The backend must use V5Model (defined in recover_v5_thresholds.py) "
            "until the architecture is consolidated into a canonical file."
        ),
    }


    # --------------------------------------------------------
    # Save
    # --------------------------------------------------------

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2)

    print()
    print("=" * 70)
    print("V5 CONFIG SAVED")
    print("=" * 70)
    print(f"\n  {OUTPUT_PATH.resolve()}")
    print()
    print("Summary:")
    print(f"  Validation Macro-F1 : {val_macro_f1:.4f}")
    print(f"  Validation Accuracy : {accuracy:.4f}")
    print(f"  Inference method    : argmax(softmax(icbhi_head))")
    print(f"  No thresholds needed (not a binary-attribute model)")
    print()
    print("=" * 70)
    print("COMPLETE")
    print("=" * 70)


if __name__ == "__main__":
    main()
