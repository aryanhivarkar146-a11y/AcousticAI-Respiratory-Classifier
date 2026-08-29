import torch
import torch.nn as nn


# ============================================================
# OPTION B V10
# CNN + TEMPORAL MODEL
#
# Purpose:
#
#   Preserve temporal information instead of immediately
#   collapsing the CNN feature map with global average pooling.
#
# Input:
#   [B, 1, 128, 188]
#
# Output:
#   [B, 4]
#
# Classes:
#   0 = normal
#   1 = wheeze
#   2 = crackle
#   3 = wheeze_crackle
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


# ============================================================
# TEMPORAL ATTENTION
#
# Input:
#   [B, T, F]
#
# Output:
#   [B, F]
# ============================================================

class TemporalAttention(nn.Module):

    def __init__(
        self,
        feature_dim,
    ):

        super().__init__()

        self.score = nn.Sequential(

            nn.Linear(
                feature_dim,
                feature_dim // 2,
            ),

            nn.Tanh(),

            nn.Linear(
                feature_dim // 2,
                1,
            ),
        )

    def forward(self, x):

        # x:
        # [B, T, F]

        scores = self.score(
            x
        )

        # [B, T, 1]

        weights = torch.softmax(
            scores,
            dim=1,
        )

        # Weighted temporal pooling.

        pooled = torch.sum(
            x * weights,
            dim=1,
        )

        # [B, F]

        return pooled


# ============================================================
# V10 ACOUSTIC BACKBONE
#
# Difference from V5:
#
# V5:
#
#   CNN
#    ↓
#   AdaptiveAvgPool2d(1,1)
#
# V10:
#
#   CNN
#    ↓
#   feature map
#    ↓
#   retain TIME axis
#    ↓
#   temporal encoder
# ============================================================

class TemporalAcousticBackbone(nn.Module):

    def __init__(self):

        super().__init__()

        self.features = nn.Sequential(

            # ------------------------------------------------
            # Input:
            # [B, 1, 128, 188]
            # ------------------------------------------------

            ConvBlock(
                1,
                16,
                stride=2,
            ),

            # [B, 16, 64, 94]

            ConvBlock(
                16,
                32,
                stride=2,
            ),

            # [B, 32, 32, 47]

            ConvBlock(
                32,
                64,
                stride=2,
            ),

            # [B, 64, 16, 24]

            ConvBlock(
                64,
                128,
                stride=2,
            ),

            # [B, 128, 8, 12]

            ConvBlock(
                128,
                192,
                stride=2,
            ),

            # [B, 192, 4, 6]
        )

        # ----------------------------------------------------
        # Reduce frequency axis only.
        #
        # Keep the temporal axis.
        #
        # [B, 192, 4, 6]
        #       ↓
        # [B, 192, 1, 6]
        # ----------------------------------------------------

        self.frequency_pool = (
            nn.AdaptiveAvgPool2d(
                (1, 6)
            )
        )

        # ----------------------------------------------------
        # Temporal encoder
        #
        # After squeeze/transpose:
        #
        # [B, 6, 192]
        #
        # Bidirectional GRU:
        #
        # hidden = 64
        # directions = 2
        #
        # output:
        #
        # [B, 6, 128]
        # ----------------------------------------------------

        self.temporal_encoder = nn.GRU(

            input_size=192,

            hidden_size=64,

            num_layers=1,

            batch_first=True,

            bidirectional=True,

            dropout=0.0,
        )

        # ----------------------------------------------------
        # Temporal attention
        #
        # Input:
        # [B, 6, 128]
        #
        # Output:
        # [B, 128]
        # ----------------------------------------------------

        self.attention = (
            TemporalAttention(
                feature_dim=128
            )
        )

    def forward(self, x):

        # ----------------------------------------------------
        # CNN
        # ----------------------------------------------------

        x = self.features(
            x
        )

        # ----------------------------------------------------
        # Frequency pooling only
        # ----------------------------------------------------

        x = self.frequency_pool(
            x
        )

        # Current:
        #
        # [B, 192, 1, 6]

        # Remove frequency dimension.

        x = x.squeeze(
            dim=2
        )

        # [B, 192, 6]

        # Move time to dimension 1.

        x = x.transpose(
            1,
            2,
        )

        # [B, 6, 192]

        # ----------------------------------------------------
        # Temporal encoding
        # ----------------------------------------------------

        x, _ = (
            self.temporal_encoder(
                x
            )
        )

        # [B, 6, 128]

        # ----------------------------------------------------
        # Temporal attention
        # ----------------------------------------------------

        x = self.attention(
            x
        )

        # [B, 128]

        return x


# ============================================================
# V10 ICBHI MODEL
# ============================================================

class OptionBV10Model(nn.Module):

    def __init__(
        self,
        num_classes=4,
    ):

        super().__init__()

        self.backbone = (
            TemporalAcousticBackbone()
        )

        # ----------------------------------------------------
        # Final embedding
        # ----------------------------------------------------

        self.embedding = nn.Sequential(

            nn.Linear(
                128,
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
        # ICBHI classifier
        # ----------------------------------------------------

        self.icbhi_head = nn.Linear(
            128,
            num_classes,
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

    def forward(
        self,
        x,
    ):

        embedding = (
            self.extract_embedding(
                x
            )
        )

        logits = (
            self.icbhi_head(
                embedding
            )
        )

        return logits


# ============================================================
# PARAMETER COUNT
# ============================================================

def count_parameters(
    model,
):

    total = sum(
        parameter.numel()
        for parameter
        in model.parameters()
    )

    trainable = sum(
        parameter.numel()
        for parameter
        in model.parameters()
        if parameter.requires_grad
    )

    return (
        total,
        trainable,
    )


# ============================================================
# FORWARD-PASS TEST
# ============================================================

if __name__ == "__main__":

    print()
    print(
        "=" * 70
    )

    print(
        "OPTION B V10 TEMPORAL MODEL TEST"
    )

    print(
        "=" * 70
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

    # --------------------------------------------------------
    # Model
    # --------------------------------------------------------

    model = (
        OptionBV10Model()
        .to(device)
    )

    # --------------------------------------------------------
    # Parameter count
    # --------------------------------------------------------

    total, trainable = (
        count_parameters(
            model
        )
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

    # --------------------------------------------------------
    # Fake Mel batch
    # --------------------------------------------------------

    x = torch.randn(
        8,
        1,
        128,
        188,
        device=device,
    )

    print()
    print(
        f"Input shape: "
        f"{tuple(x.shape)}"
    )

    # --------------------------------------------------------
    # Forward pass
    # --------------------------------------------------------

    model.eval()

    with torch.no_grad():

        logits = model(
            x
        )

        embedding = (
            model.extract_embedding(
                x
            )
        )

    print()
    print(
        f"Output shape: "
        f"{tuple(logits.shape)}"
    )

    print(
        f"Embedding shape: "
        f"{tuple(embedding.shape)}"
    )

    # --------------------------------------------------------
    # Probability test
    # --------------------------------------------------------

    probabilities = (
        torch.softmax(
            logits,
            dim=1,
        )
    )

    probability_sums = (
        probabilities.sum(
            dim=1
        )
    )

    print()
    print(
        "Probability sums:"
    )

    print(
        probability_sums
    )

    if not torch.allclose(
        probability_sums,
        torch.ones_like(
            probability_sums
        ),
        atol=1e-5,
    ):

        raise RuntimeError(
            "Probability sums are invalid."
        )

    # --------------------------------------------------------
    # Backpropagation test
    # --------------------------------------------------------

    model.train()

    logits = model(
        x
    )

    labels = torch.randint(
        0,
        4,
        (
            8,
        ),
        device=device,
    )

    criterion = (
        nn.CrossEntropyLoss()
    )

    loss = criterion(
        logits,
        labels,
    )

    loss.backward()

    print()
    print(
        f"Backpropagation test loss: "
        f"{loss.item():.6f}"
    )

    # --------------------------------------------------------
    # Final
    # --------------------------------------------------------

    print()
    print(
        "=" * 70
    )

    print(
        "V10 MODEL FORWARD/BACKPROP TEST COMPLETE"
    )

    print(
        "=" * 70
    )