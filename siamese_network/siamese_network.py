import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models


# ==================================================
# 1. Basic Residual Block
# ==================================================

class BasicBlock(nn.Module):

    expansion = 1

    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()

        self.conv1 = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=3,
            stride=stride,
            padding=1,
            bias=False
        )

        self.bn1 = nn.BatchNorm2d(out_channels)

        self.conv2 = nn.Conv2d(
            out_channels,
            out_channels,
            kernel_size=3,
            stride=1,
            padding=1,
            bias=False
        )

        self.bn2 = nn.BatchNorm2d(out_channels)

        self.relu = nn.ReLU(inplace=True)

        # Shortcut / Downsample
        self.downsample = None

        if stride != 1 or in_channels != out_channels:

            self.downsample = nn.Sequential(
                nn.Conv2d(
                    in_channels,
                    out_channels,
                    kernel_size=1,
                    stride=stride,
                    bias=False
                ),
                nn.BatchNorm2d(out_channels)
            )

    def forward(self, x):

        identity = x

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)

        if self.downsample is not None:
            identity = self.downsample(x)

        out += identity
        out = self.relu(out)

        return out


# ==================================================
# 2. Manual ResNet18 Architecture
# ==================================================

class ResNet18(nn.Module):

    def __init__(self, num_classes=1000):
        super().__init__()

        self.in_channels = 64

        # Initial Convolution
        self.conv1 = nn.Conv2d(
            3,
            64,
            kernel_size=7,
            stride=2,
            padding=3,
            bias=False
        )

        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)

        # Max Pooling
        self.maxpool = nn.MaxPool2d(
            kernel_size=3,
            stride=2,
            padding=1
        )

        # Four ResNet Stages
        self.layer1 = self._make_layer(64, 2, stride=1)
        self.layer2 = self._make_layer(128, 2, stride=2)
        self.layer3 = self._make_layer(256, 2, stride=2)
        self.layer4 = self._make_layer(512, 2, stride=2)

        # Global Average Pooling
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))

        # Original Classification Layer
        self.fc = nn.Linear(512, num_classes)

        self._initialize_weights()

    def _make_layer(self, out_channels, blocks, stride):

        layers = []

        # First Block
        layers.append(
            BasicBlock(
                self.in_channels,
                out_channels,
                stride
            )
        )

        self.in_channels = out_channels

        # Remaining Blocks
        for _ in range(1, blocks):

            layers.append(
                BasicBlock(
                    self.in_channels,
                    out_channels
                )
            )

        return nn.Sequential(*layers)

    def _initialize_weights(self):

        for module in self.modules():

            if isinstance(module, nn.Conv2d):

                nn.init.kaiming_normal_(
                    module.weight,
                    mode="fan_out",
                    nonlinearity="relu"
                )

            elif isinstance(module, nn.BatchNorm2d):

                nn.init.constant_(module.weight, 1)
                nn.init.constant_(module.bias, 0)

    def forward(self, x):

        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)

        x = self.maxpool(x)

        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)

        x = self.avgpool(x)
        x = torch.flatten(x, 1)

        x = self.fc(x)

        return x


# ==================================================
# 3. Siamese Network
# ==================================================

class SiameseNetwork(nn.Module):

    def __init__(self, embedding_dim=128, pretrained=True):
        super().__init__()

        self.embedding_dim = embedding_dim

        # Create Manual ResNet18
        self.backbone = ResNet18(num_classes=1000)

        # Load Official Pretrained Weights
        if pretrained:

            weights = models.ResNet18_Weights.DEFAULT

            state_dict = weights.get_state_dict(
                progress=True,
                check_hash=True
            )

            self.backbone.load_state_dict(
                state_dict,
                strict=True
            )

        # Remove Original Classification Layer
        self.backbone.fc = nn.Identity()

        # Embedding Head
        self.embedding_head = nn.Sequential(

            nn.Linear(512, 256),

            nn.LayerNorm(256),

            nn.ReLU(),

            nn.Dropout(0.2),

            nn.Linear(256, embedding_dim)
        )

    def forward_once(self, images):

        if images.ndim != 4 or images.shape[1] != 3:

            raise ValueError(
                "Expected input shape [B, 3, H, W]"
            )

        features = self.backbone(images)

        embeddings = self.embedding_head(features)

        embeddings = F.normalize(
            embeddings,
            p=2,
            dim=1
        )

        return embeddings

    def forward(self, img1, img2):

        if img1.shape != img2.shape:
            raise ValueError(
                "Both input batches must have the same shape"
            )

        batch_size = img1.size(0)

        # Combine both image batches
        images = torch.cat([img1, img2], dim=0)

        # One shared forward pass
        embeddings = self.forward_once(images)

        # Separate the embeddings
        embedding1 = embeddings[:batch_size]
        embedding2 = embeddings[batch_size:]

        return embedding1, embedding2

    def get_embedding(self, images):

        was_training = self.training

        self.eval()

        try:

            with torch.inference_mode():

                return self.forward_once(images)

        finally:

            self.train(was_training)


# ==================================================
# 4. Save Checkpoint
# ==================================================

def save_checkpoint(model, checkpoint_path):

    checkpoint = {
        "architecture": "ResNet18_Siamese",
        "embedding_dim": model.embedding_dim,
        "model_state_dict": model.state_dict()
    }

    torch.save(checkpoint, checkpoint_path)

    print(f"Checkpoint saved: {checkpoint_path}")


# ==================================================
# 5. Load Checkpoint
# ==================================================

def load_checkpoint(checkpoint_path, device="cpu"):

    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=True
    )

    if checkpoint["architecture"] != "ResNet18_Siamese":

        raise ValueError(
            "Unsupported model architecture"
        )

    model = SiameseNetwork(
        embedding_dim=checkpoint["embedding_dim"],
        pretrained=False
    )

    model.load_state_dict(
        checkpoint["model_state_dict"],
        strict=True
    )

    model = model.to(device)

    return model
