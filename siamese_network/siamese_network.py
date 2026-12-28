from pathlib import Path
import torch
import torch.nn as nn
import torch.nn.functional as F


class BasicBlock(nn.Module):
    expansion = 1

    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.downsample = None
        if stride != 1 or in_channels != out_channels:
            self.downsample = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels),
            )

    def forward(self, x):
        identity = x
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        if self.downsample is not None:
            identity = self.downsample(x)
        return self.relu(out + identity)


class ResNet18(nn.Module):
    def __init__(self, num_classes=1000):
        super().__init__()
        self.in_channels = 64
        self.conv1 = nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)

        self.layer1 = self._make_layer(64, 2, stride=1)
        self.layer2 = self._make_layer(128, 2, stride=2)
        self.layer3 = self._make_layer(256, 2, stride=2)
        self.layer4 = self._make_layer(512, 2, stride=2)

        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(512, num_classes)
        self._initialize_weights()

    def _make_layer(self, out_channels, blocks, stride):
        layers = [BasicBlock(self.in_channels, out_channels, stride)]
        self.in_channels = out_channels
        for _ in range(1, blocks):
            layers.append(BasicBlock(self.in_channels, out_channels))
        return nn.Sequential(*layers)

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def forward(self, x):
        x = self.maxpool(self.relu(self.bn1(self.conv1(x))))
        x = self.layer4(self.layer3(self.layer2(self.layer1(x))))
        x = torch.flatten(self.avgpool(x), 1)
        return self.fc(x)


class SiameseNetwork(nn.Module):
    def __init__(self, embedding_dim=128, classifier_ckpt=None):
        super().__init__()
        self.embedding_dim = embedding_dim
        self.backbone = ResNet18(num_classes=1000)

        # Optional warm-start from OUR OWN scratch-trained classifier (zero external weights)
        if classifier_ckpt is not None and Path(classifier_ckpt).exists():
            sd = torch.load(classifier_ckpt, map_location="cpu", weights_only=True)
            backbone_sd = {k: v for k, v in sd.items() if not k.startswith("fc.")}
            self.backbone.load_state_dict(backbone_sd, strict=False)
            print(f"Loaded own scratch-trained backbone from {classifier_ckpt}")

        self.backbone.fc = nn.Identity()

        self.embedding_head = nn.Sequential(
            nn.Linear(512, 256),
            nn.LayerNorm(256),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(256, embedding_dim),
        )

    def forward_once(self, images):
        if images.ndim != 4 or images.shape[1] != 3:
            raise ValueError("Expected input shape [B, 3, H, W]")
        features = self.backbone(images)
        embeddings = self.embedding_head(features)
        return F.normalize(embeddings, p=2, dim=1)

    def forward(self, img1, img2):
        if img1.shape != img2.shape:
            raise ValueError("Both input batches must have the same shape")
        batch_size = img1.size(0)
        embeddings = self.forward_once(torch.cat([img1, img2], dim=0))
        return embeddings[:batch_size], embeddings[batch_size:]

    def get_embedding(self, images):
        was_training = self.training
        self.eval()
        try:
            with torch.inference_mode():
                return self.forward_once(images)
        finally:
            self.train(was_training)


def save_checkpoint(model, checkpoint_path):
    checkpoint = {
        "architecture": "ResNet18_Siamese",
        "embedding_dim": model.embedding_dim,
        "model_state_dict": model.state_dict(),
    }
    torch.save(checkpoint, checkpoint_path)
    print(f"Checkpoint saved: {checkpoint_path}")


def load_checkpoint(checkpoint_path, device="cpu"):
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    if checkpoint["architecture"] != "ResNet18_Siamese":
        raise ValueError("Unsupported model architecture")
    model = SiameseNetwork(embedding_dim=checkpoint["embedding_dim"])
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    return model.to(device)
