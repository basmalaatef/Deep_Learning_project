import torch.nn as nn
from torchvision import models
from classification import config as C


def build_model(num_classes):
    weights = models.ResNet50_Weights.IMAGENET1K_V2 if C.PRETRAINED else None
    model = models.resnet50(weights=weights)
    if C.FREEZE_BACKBONE:
        for p in model.parameters():
            p.requires_grad = False
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model