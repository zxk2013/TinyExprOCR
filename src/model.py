# -*- coding: utf-8 -*-
"""小型 CNN 分类器：1×32×32 灰度字符 -> 16 类 logits。约 0.16M 参数，CPU 毫秒级推理。"""
import torch
import torch.nn as nn


class CharCNN(nn.Module):
    def __init__(self, num_classes: int = 16):
        super().__init__()
        def block(cin, cout):
            return [nn.Conv2d(cin, cout, 3, padding=1, bias=False),
                    nn.BatchNorm2d(cout), nn.ReLU(inplace=True)]

        self.features = nn.Sequential(
            *block(1, 16), *block(16, 16), nn.MaxPool2d(2),   # 16×16
            *block(16, 32), *block(32, 32), nn.MaxPool2d(2),  # 8×8
            *block(32, 64), nn.MaxPool2d(2),                  # 4×4
        )
        self.classifier = nn.Sequential(
            nn.Flatten(), nn.Linear(64 * 4 * 4, 128), nn.ReLU(inplace=True),
            nn.Dropout(0.2), nn.Linear(128, num_classes),
        )

    def forward(self, x):
        return self.classifier(self.features(x))


if __name__ == "__main__":
    m = CharCNN()
    n = sum(p.numel() for p in m.parameters())
    print(f"params: {n:,}")
    print(m(torch.zeros(2, 1, 32, 32)).shape)
