"""Network definition. Must match the training notebook layer for layer."""
import torch
import torch.nn as nn
import torchvision.models as models


class BoneAgeNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = models.resnet50(weights=None)  # trained weights are loaded later
        self.backbone.fc = nn.Identity()
        self.sex = nn.Sequential(nn.Linear(1, 32), nn.ReLU())
        self.head = nn.Sequential(nn.Linear(2048 + 32, 256), nn.ReLU(),
                                  nn.Dropout(0.3), nn.Linear(256, 1))

    def forward(self, x, sex):
        return self.head(torch.cat([self.backbone(x), self.sex(sex)], 1)).squeeze(1)
