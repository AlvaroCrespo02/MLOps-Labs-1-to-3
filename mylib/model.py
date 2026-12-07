import torch
from torch import nn
from torchvision.models import get_model

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class Normalize(nn.Module):
    """Normalize [0, 1] images with ImageNet statistics. Exported inside the ONNX file."""

    def __init__(self, mean=IMAGENET_MEAN, std=IMAGENET_STD):
        super().__init__()
        self.register_buffer("mean", torch.tensor(mean).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(std).view(1, 3, 1, 1))

    def forward(self, x):
        return (x - self.mean) / self.std


def build_model(model_name: str, num_classes: int) -> nn.Sequential:
    """Pretrained backbone with a new, trainable head, preceded by normalization."""
    backbone = get_model(model_name, weights="IMAGENET1K_V1")

    # Freeze the whole pretrained network...
    for param in backbone.parameters():
        param.requires_grad = False

    # ...then replace the final layer. New layers are trainable by default.
    if model_name == "resnet18":
        backbone.fc = nn.Linear(backbone.fc.in_features, num_classes)
    else:  # mobilenet_v2, mobilenet_v3_small, efficientnet_b0: last layer of classifier
        backbone.classifier[-1] = nn.Linear(
            backbone.classifier[-1].in_features, num_classes
        )

    return nn.Sequential(Normalize(), backbone)
