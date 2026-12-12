import torch
from torch import nn
from torchvision.models import ResNet50_Weights, resnet50

from .pose import ImageNetModel


def resnet_classifier(dropout: float, pretrained: bool) -> ImageNetModel:
    weights = ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
    backbone = resnet50(weights=weights)
    width = backbone.fc.in_features
    backbone.fc = nn.Identity()
    return ImageNetModel(backbone.to(memory_format=torch.channels_last), width, dropout)
