import torch.nn as nn
from classification import config as C
from classification.resnet import ResNet18


def build_model(num_classes, pretrained=None):
    """ResNet18 for vessel-type classification.

    Default (C.PRETRAINED = False): our own ResNet18, random init, trained from scratch.
    pretrained=True: optionally loads ImageNet weights into our architecture
    (transfer learning) and applies the freeze settings from config.
    Output: logits of shape [batch, num_classes].
    """
    if pretrained is None:
        pretrained = C.PRETRAINED

    if not pretrained:
        return ResNet18(num_classes=num_classes)

    # --- optional transfer learning path (not used when training from scratch) ---
    from torchvision import models   # imported only here, just to fetch weights
    model = ResNet18(num_classes=1000)
    tv = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
    model.load_state_dict(tv.state_dict())

    if C.FREEZE_BACKBONE:
        for p in model.parameters():
            p.requires_grad = False
    if C.UNFREEZE_LAYER4:
        for p in model.layer4.parameters():
            p.requires_grad = True

    model.fc = nn.Linear(512, num_classes)
    return model