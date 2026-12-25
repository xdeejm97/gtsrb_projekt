"""Dwa modele do porównania: własna CNN i ResNet18."""
from torch import nn
from torchvision import models


def simple_cnn(classes=43):
    def block(i, o):
        return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o),
                             nn.ReLU(), nn.MaxPool2d(2))

    return nn.Sequential(
        block(3, 32), block(32, 64), block(64, 128),  # 64x64 -> 8x8
        nn.Flatten(),
        nn.Linear(128 * 8 * 8, 256), nn.ReLU(), nn.Dropout(0.4),
        nn.Linear(256, classes),
    )


def resnet18(classes=43):
    model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
    model.fc = nn.Linear(model.fc.in_features, classes)
    return model


MODELS = {"cnn": simple_cnn, "resnet18": resnet18}
