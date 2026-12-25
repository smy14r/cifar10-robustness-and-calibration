import torch
from torch import Tensor, nn
from torchvision.models import resnet18


class CifarResNet18(nn.Module):
    """Accept raw RGB images in [0, 1]; normalize inside the model."""

    def __init__(self) -> None:
        super().__init__()
        self.register_buffer("mean", torch.tensor([0.4914, 0.4822, 0.4465]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.2470, 0.2435, 0.2616]).view(1, 3, 1, 1))
        self.network = resnet18(weights=None, num_classes=10)
        self.network.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
        self.network.maxpool = nn.Identity()

    def forward(self, images: Tensor) -> Tensor:
        return self.network((images - self.mean) / self.std)
