import torch
import torch.nn as nn

from option_b_dataset_backup import AcousticDataset, load_manifests


# ============================================================
# OPTION B V8
# DUAL ACOUSTIC ATTRIBUTE MODEL
#
# Instead of directly predicting:
#
#   normal
#   wheeze
#   crackle
#   wheeze_crackle
#
# we predict:
#
#   wheeze_present
#   crackle_present
#
# and reconstruct the four ICBHI classes.
# ============================================================


# ============================================================
# CONVOLUTIONAL BLOCK
# ============================================================

class ConvBlock(nn.Module):

    def __init__(
        self,
        in_channels,
        out_channels,
        stride=1,
        dropout=0.0,
    ):

        super().__init__()

        self.conv = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=3,
            stride=stride,
            padding=1,
            bias=False,
        )

        groups = min(
            8,
            out_channels
        )

        while (
            out_channels % groups != 0
            and groups > 1
        ):
            groups -= 1

        self.norm = nn.GroupNorm(
            groups,
            out_channels,
        )

        self.activation = nn.ReLU(
            inplace=True
        )

        self.dropout = nn.Dropout2d(
            p=dropout
        )

    def forward(self, x):

        x = self.conv(x)
        x = self.norm(x)
        x = self.activation(x)
        x = self.dropout(x)

        return x


# ============================================================
# ACOUSTIC BACKBONE
# ============================================================

class AcousticBackbone(nn.Module):

    def __init__(self):

        super().__init__()

        self.features = nn.Sequential(

            ConvBlock(
                1,
                16,
                stride=2,
                dropout=0.05,
            ),

            ConvBlock(
                16,
                32,
                stride=2,
                dropout=0.08,
            ),

            ConvBlock(
                32,
                64,
                stride=2,
                dropout=0.10,
            ),

            ConvBlock(
                64,
                128,
                stride=2,
                dropout=0.12,
            ),

            ConvBlock(
                128,
                192,
                stride=2,
                dropout=0.15,
            ),
        )

        self.pool = nn.AdaptiveAvgPool2d(
            (1, 1)
        )

    def forward(self, x):

        x = self.features(x)

        x = self.pool(x)

        x = torch.flatten(
            x,
            start_dim=1,
        )

        return x


# ============================================================
# V8 MODEL
# ============================================================

class OptionBModel(nn.Module):

    def __init__(self):

        super().__init__()

        self.backbone = AcousticBackbone()

        self.embedding = nn.Sequential(

            nn.Linear(
                192,
                128,
            ),

            nn.ReLU(
                inplace=True
            ),

            nn.Dropout(
                p=0.30
            ),
        )

        # ----------------------------------------------------
        # Binary acoustic attributes
        #
        # Output 0:
        #   wheeze probability/logit
        #
        # Output 1:
        #   crackle probability/logit
        # ----------------------------------------------------

        self.wheeze_head = nn.Linear(
            128,
            1,
        )

        self.crackle_head = nn.Linear(
            128,
            1,
        )

    def extract_embedding(self, x):

        features = self.backbone(x)

        embedding = self.embedding(
            features
        )

        return embedding

    def forward(self, x):

        embedding = self.extract_embedding(
            x
        )

        wheeze_logits = (
            self.wheeze_head(
                embedding
            )
            .squeeze(1)
        )

        crackle_logits = (
            self.crackle_head(
                embedding
            )
            .squeeze(1)
        )

        return torch.stack(
            [
                wheeze_logits,
                crackle_logits,
            ],
            dim=1,
        )


# ============================================================
# CONVERT FOUR-CLASS ICBHI LABEL
# TO TWO BINARY TARGETS
# ============================================================

def icbhi_to_attributes(labels):

    """
    Original ICBHI labels:

        0 = normal
        1 = wheeze
        2 = crackle
        3 = wheeze_crackle

    New representation:

        column 0 = wheeze present
        column 1 = crackle present
    """

    wheeze = (
        (labels == 1)
        |
        (labels == 3)
    ).float()

    crackle = (
        (labels == 2)
        |
        (labels == 3)
    ).float()

    return torch.stack(
        [
            wheeze,
            crackle,
        ],
        dim=1,
    )


# ============================================================
# CONVERT ATTRIBUTE PREDICTIONS
# BACK TO FOUR ICBHI CLASSES
# ============================================================

def attributes_to_icbhi(
    wheeze,
    crackle,
):

    predictions = torch.zeros_like(
        wheeze,
        dtype=torch.long,
    )

    # wheeze only
    predictions[
        (wheeze == 1)
        &
        (crackle == 0)
    ] = 1

    # crackle only
    predictions[
        (wheeze == 0)
        &
        (crackle == 1)
    ] = 2

    # both
    predictions[
        (wheeze == 1)
        &
        (crackle == 1)
    ] = 3

    # neither remains 0 = normal

    return predictions


# ============================================================
# PARAMETER COUNT
# ============================================================

def count_parameters(model):

    total = sum(
        p.numel()
        for p in model.parameters()
    )

    trainable = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

    return total, trainable

# ============================================================
# BUILD DATASETS
# ============================================================

def build_datasets(
    split="train"
):

    if split not in {
        "train",
        "validation",
        "test",
    }:
        raise ValueError(
            f"Invalid split: {split}"
        )

    # --------------------------------------------------------
    # Load manifests
    # --------------------------------------------------------

    icbhi_df, coswara_df = (
        load_manifests()
    )

    # --------------------------------------------------------
    # Select split
    # --------------------------------------------------------

    icbhi_split = (
        icbhi_df[
            icbhi_df["split"] == split
        ]
        .reset_index(
            drop=True
        )
    )

    coswara_split = (
        coswara_df[
            coswara_df["split"] == split
        ]
        .reset_index(
            drop=True
        )
    )

    # --------------------------------------------------------
    # Create datasets
    # --------------------------------------------------------

    icbhi_dataset = AcousticDataset(
        icbhi_split,
        dataset_name="icbhi",
    )

    coswara_dataset = AcousticDataset(
        coswara_split,
        dataset_name="coswara",
    )

    return (
        icbhi_dataset,
        coswara_dataset,
    )
# ============================================================
# TEST
# ============================================================

if __name__ == "__main__":

    print("=" * 70)
    print("OPTION B V8 MODEL TEST")
    print("=" * 70)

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

    model = OptionBModel().to(
        device
    )

    total, trainable = (
        count_parameters(model)
    )

    print()
    print(
        f"Total parameters: "
        f"{total:,}"
    )

    print(
        f"Trainable parameters: "
        f"{trainable:,}"
    )

    x = torch.randn(
        8,
        1,
        128,
        188,
        device=device,
    )

    model.eval()

    with torch.no_grad():

        logits = model(x)

    print()
    print(
        f"Input shape: "
        f"{tuple(x.shape)}"
    )

    print(
        f"Output shape: "
        f"{tuple(logits.shape)}"
    )

    fake_labels = torch.tensor(
        [0, 1, 2, 3],
        device=device,
    )

    attributes = (
        icbhi_to_attributes(
            fake_labels
        )
    )

    print()
    print(
        "Attribute conversion test:"
    )

    print(
        "Original:",
        fake_labels.cpu().tolist()
    )

    print(
        "Attributes:",
        attributes.cpu().tolist()
    )

    reconstructed = (
        attributes_to_icbhi(
            attributes[:, 0].long(),
            attributes[:, 1].long(),
        )
    )

    print(
        "Reconstructed:",
        reconstructed.cpu().tolist()
    )

    print()
    print("=" * 70)
    print("V8 MODEL TEST COMPLETE")
    print("=" * 70)