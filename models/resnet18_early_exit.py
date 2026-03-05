import torch
import torch.nn as nn
import torchvision.models as models


class EarlyExitResNet18(nn.Module):

    def __init__(self, num_classes=10):
        super().__init__()

        base = models.resnet18(weights=None)

        self.conv1 = base.conv1
        self.bn1 = base.bn1
        self.relu = base.relu
        self.maxpool = base.maxpool

        self.layer1 = base.layer1
        self.layer2 = base.layer2
        self.layer3 = base.layer3
        self.layer4 = base.layer4

        # EARLY EXIT
        self.exit1 = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(128, num_classes)
        )

        # FINAL EXIT
        self.exit2 = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(512, num_classes)
        )

    def forward(self, x):

        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)

        x = self.layer1(x)
        x = self.layer2(x)

        logits_exit1 = self.exit1(x)

        x = self.layer3(x)
        x = self.layer4(x)

        logits_exit2 = self.exit2(x)

        return {
            "exit1": logits_exit1,
            "exit2": logits_exit2
        }