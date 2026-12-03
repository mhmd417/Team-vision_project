"""
Model definitions for Arabic-Indic handwritten digit recognition (10 classes).

Supported architectures:
- custom_cnn: a small CNN trained from scratch
- resnet18: ImageNet-pretrained ResNet18 (Transfer Learning)
- mobilenet_v2: ImageNet-pretrained MobileNetV2 (Transfer Learning)

Expected input:
    Float tensor with shape [batch, 1, height, width], grayscale, values in [0, 1].
For pretrained models, grayscale is replicated into 3 channels and resized/normalized
using the ImageNet preprocessing described in README.md.
"""

from typing import Optional
import torch
from torch import nn
from torchvision import models


NUM_CLASSES = 10


class CustomCNN(nn.Module):
    """Simple CNN baseline for 10-class grayscale digit classification."""

    def __init__(self, num_classes: int = NUM_CLASSES):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),

            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(p=0.30),
            nn.Linear(128, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        return self.classifier(x)


class GrayscaleToRGB(nn.Module):
    """Convert [B,1,H,W] grayscale tensors to [B,3,H,W] for ImageNet models."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 4:
            raise ValueError(
                f"Expected a 4D tensor [B,C,H,W], received shape {tuple(x.shape)}"
            )
        if x.shape[1] == 1:
            return x.repeat(1, 3, 1, 1)
        if x.shape[1] == 3:
            return x
        raise ValueError(
            f"Expected 1 grayscale or 3 RGB channels, received {x.shape[1]}"
        )


class PretrainedDigitModel(nn.Module):
    """Wrap an ImageNet-pretrained backbone for grayscale digit classification."""

    def __init__(self, backbone: nn.Module, num_classes: int, freeze_backbone: bool):
        super().__init__()
        self.to_rgb = GrayscaleToRGB()
        self.backbone = backbone

        if freeze_backbone:
            for parameter in self.backbone.parameters():
                parameter.requires_grad = False

        # Keep the replacement classification head trainable.
        if hasattr(self.backbone, "fc"):  # ResNet family
            in_features = self.backbone.fc.in_features
            self.backbone.fc = nn.Linear(in_features, num_classes)
        elif hasattr(self.backbone, "classifier"):  # MobileNet family
            old_head = self.backbone.classifier[-1]
            in_features = old_head.in_features
            self.backbone.classifier[-1] = nn.Linear(in_features, num_classes)
        else:
            raise TypeError("Unsupported backbone: no known classification head.")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.to_rgb(x)
        return self.backbone(x)


def build_model(
    model_name: str = "resnet18",
    num_classes: int = NUM_CLASSES,
    pretrained: bool = True,
    freeze_backbone: bool = True,
) -> nn.Module:
    """
    Build a digit classifier.

    Args:
        model_name: "custom_cnn", "resnet18", or "mobilenet_v2".
        num_classes: Number of output classes (10 for digits 0-9).
        pretrained: Load ImageNet weights for ResNet18/MobileNetV2.
                    First use may require an internet connection.
        freeze_backbone: If True, freeze pretrained feature layers and train
                         only the newly-created classification head.

    Returns:
        A PyTorch model that outputs raw logits of shape [B, num_classes].
    """
    name = model_name.lower().strip()

    if num_classes < 2:
        raise ValueError("num_classes must be at least 2.")

    if name == "custom_cnn":
        return CustomCNN(num_classes=num_classes)

    if name == "resnet18":
        weights = models.ResNet18_Weights.DEFAULT if pretrained else None
        backbone = models.resnet18(weights=weights)
        return PretrainedDigitModel(backbone, num_classes, freeze_backbone)

    if name in ("mobilenet_v2", "mobilenetv2"):
        weights = models.MobileNet_V2_Weights.DEFAULT if pretrained else None
        backbone = models.mobilenet_v2(weights=weights)
        return PretrainedDigitModel(backbone, num_classes, freeze_backbone)

    raise ValueError(
        "Unknown model_name. Choose: 'custom_cnn', 'resnet18', 'mobilenet_v2'."
    )


def count_parameters(model: nn.Module, trainable_only: bool = False) -> int:
    """Return total or trainable parameter count."""
    return sum(
        p.numel()
        for p in model.parameters()
        if (p.requires_grad or not trainable_only)
    )


if __name__ == "__main__":
    # Basic shape test. This checks the model interface, not model accuracy.
    for architecture in ("custom_cnn", "resnet18", "mobilenet_v2"):
        net = build_model(
            architecture,
            num_classes=10,
            pretrained=False,   # avoids downloading weights for this test
            freeze_backbone=True,
        )
        dummy = torch.randn(2, 1, 224, 224)
        with torch.no_grad():
            output = net(dummy)
        print(
            f"{architecture}: output={tuple(output.shape)}, "
            f"trainable_parameters={count_parameters(net, trainable_only=True):,}"
        )
        assert output.shape == (2, 10)
