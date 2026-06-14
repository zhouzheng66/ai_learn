import torch
import torch.nn as nn
from torch.hub import load_state_dict_from_url


__all__ = ["AlexNet", "alexnet", "load_pretrained_weights"]

WEIGHTS_URL = "https://download.pytorch.org/models/alexnet-owt-7be5be79.pth"


class AlexNet(nn.Module):
    def __init__(self, num_classes: int = 1000, dropout: float = 0.5) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=11, stride=4, padding=2),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2),
            nn.Conv2d(64, 192, kernel_size=5, padding=2),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2),
            nn.Conv2d(192, 384, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(384, 256, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2),
        )
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(256 * 6 * 6, 4096),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout),
            nn.Linear(4096, 4096),
            nn.ReLU(inplace=True),
            nn.Linear(4096, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.classifier(x)
        return x


def load_pretrained_weights(model: AlexNet, progress: bool = True) -> AlexNet:
    """Load the official TorchVision ImageNet-1K weights into an AlexNet model."""
    state_dict = load_state_dict_from_url(
        WEIGHTS_URL,
        progress=progress,
        check_hash=True,
    )
    model.load_state_dict(state_dict)
    return model


def alexnet(
    *,
    num_classes: int = 1000,
    dropout: float = 0.5,
    pretrained: bool = False,
    progress: bool = True,
) -> AlexNet:
    """Build a standalone modern PyTorch AlexNet.

    Pretrained weights require ``num_classes=1000`` because they were trained
    on ImageNet-1K.
    """
    if pretrained and num_classes != 1000:
        raise ValueError("pretrained weights require num_classes=1000")

    model = AlexNet(num_classes=num_classes, dropout=dropout)
    return load_pretrained_weights(model, progress) if pretrained else model


if __name__ == "__main__":
    model = alexnet(num_classes=200)
    sample = torch.randn(1, 3, 224, 224)
    print(model)
    print("output shape:", tuple(model(sample).shape))