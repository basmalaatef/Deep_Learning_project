import torch.nn as nn
from torchvision import models
from classification import config as C
from classification.resnet import ResNet18


def build_model(num_classes, pretrained=None):
    """ResNet18 for vessel-type classification (transfer learning).

    - Architecture: our own ResNet18 (classification/resnet.py)
    - pretrained=True loads ImageNet weights into it (default: C.PRETRAINED)
    - Backbone frozen; layer4 optionally unfrozen; new fc head is trainable
    Output: logits of shape [batch, num_classes].
    Trainable parts: model.fc, and model.layer4 if C.UNFREEZE_LAYER4.
    """
    if pretrained is None:
        pretrained = C.PRETRAINED

    model = ResNet18(num_classes=1000)              # our own architecture
    if pretrained:
        # torchvision is used ONLY to download the ImageNet weights
        tv = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
        model.load_state_dict(tv.state_dict())      # strict: fails if names differ

    if C.FREEZE_BACKBONE:
        for p in model.parameters():
            p.requires_grad = False
    if C.UNFREEZE_LAYER4:
        for p in model.layer4.parameters():
            p.requires_grad = True

    model.fc = nn.Linear(512, num_classes)          # new head (trainable)
    return model