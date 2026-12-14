import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models


class SiameseNetwork(nn.Module):
    """
    Siamese Network using a shared ResNet18 backbone.

    Input:
        Images with shape [batch_size, 3, 224, 224]

    Output:
        Normalized embeddings with shape [batch_size, 128]
    """

    def __init__(self, embedding_dim=128, pretrained=True):
        super().__init__()

        self.embedding_dim = embedding_dim

        # Load ResNet18 with optional ImageNet pretrained weights
        weights = (
            models.ResNet18_Weights.DEFAULT
            if pretrained
            else None
        )

        self.backbone = models.resnet18(weights=weights)

        # Remove the original 1000-class classification layer
        self.backbone.fc = nn.Identity()

        # Project ResNet18 features (512) into 128-dimensional embeddings
        self.embedding_head = nn.Sequential(
            nn.Linear(512, 256),
            nn.LayerNorm(256),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(256, embedding_dim)
        )

    def forward_once(self, images):
        """Extract an embedding from one batch of images."""

        if images.ndim != 4 or images.shape[1] != 3:
            raise ValueError(
                "Expected input shape [batch_size, 3, height, width]"
            )

        features = self.backbone(images)
        embeddings = self.embedding_head(features)

        # Make each embedding unit length
        embeddings = F.normalize(embeddings, p=2, dim=1)

        return embeddings

    def forward(self, img1, img2):
        """
        Process two image batches using the same shared network.

        Used during Siamese Network training.
        """
        embedding1 = self.forward_once(img1)
        embedding2 = self.forward_once(img2)

        return embedding1, embedding2

    def get_embedding(self, images):
        """
        Extract embeddings for inference.

        Temporarily switches to evaluation mode and restores
        the previous training/evaluation mode afterwards.
        """
        was_training = self.training
        self.eval()

        try:
            with torch.inference_mode():
                return self.forward_once(images)
        finally:
            self.train(was_training)


def save_checkpoint(model, checkpoint_path):
    """Save the model architecture information and learned parameters."""

    checkpoint = {
        "architecture": "ResNet18_Siamese",
        "embedding_dim": model.embedding_dim,
        "model_state_dict": model.state_dict()
    }

    torch.save(checkpoint, checkpoint_path)

    print(f"Checkpoint saved: {checkpoint_path}")


def load_checkpoint(checkpoint_path, device="cpu"):
    """Load a previously saved Siamese Network checkpoint."""

    checkpoint = torch.load(
        checkpoint_path,
        map_location=device
    )

    if checkpoint["architecture"] != "ResNet18_Siamese":
        raise ValueError("Unsupported model architecture")

    # Pretrained=False because the checkpoint already contains
    # the model's learned parameters.
    model = SiameseNetwork(
        embedding_dim=checkpoint["embedding_dim"],
        pretrained=False
    )

    model.load_state_dict(checkpoint["model_state_dict"])
    model = model.to(device)

    return model