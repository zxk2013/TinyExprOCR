# -*- coding: utf-8 -*-
"""行级 CTC 序列识别器：输入 1×32×W 灰度行图，直接输出整行字符序列。

与 CharCNN 主线的差别：不做字符级切分，把「切错」变成序列建模可容忍的噪声。
blank=0，字符类 1..16 对应 preprocess.CLASSES。
仅在高度方向下采样到 1，宽度方向只池化一次，保证时间步 T 足够容纳长串。
"""
import torch
import torch.nn as nn


class LineCTC(nn.Module):
    def __init__(self, num_classes=16, hidden=96):
        super().__init__()
        self.num_classes = num_classes
        # 高度下采样 32->1，宽度下采样 4 倍：T≈W/4，约为字符数的 2~3 倍。
        # T 过大时 CTC 会退化为「几乎全 blank 的平坦解」，学习信号被稀释。
        self.cnn = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(inplace=True),
            nn.MaxPool2d((2, 2)),                      # 16 × W/2
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(inplace=True),
            nn.MaxPool2d((2, 2)),                      # 8 × W/4
            nn.Conv2d(64, 96, 3, padding=1), nn.BatchNorm2d(96), nn.ReLU(inplace=True),
            nn.MaxPool2d((2, 1)),                      # 4 × W/4
            nn.Conv2d(96, 96, 3, padding=1), nn.BatchNorm2d(96), nn.ReLU(inplace=True),
            nn.MaxPool2d((4, 1)),                      # 1 × W/4
        )
        self.down_w = 4
        self.rnn = nn.LSTM(96, hidden, num_layers=1, batch_first=True, bidirectional=True)
        self.head = nn.Linear(hidden * 2, num_classes + 1)   # +blank

    def forward(self, x):
        # x: (B,1,32,W) -> logits (B,T,C+1)
        f = self.cnn(x)
        f = f.squeeze(2).permute(0, 2, 1).contiguous()   # (B,T,96)
        o, _ = self.rnn(f)
        return self.head(o)


def greedy_decode(logits, blank=0):
    """(T,C+1) logits -> 折叠后的类别索引序列 (0..C-1)。"""
    p = logits.argmax(-1)
    out, prev = [], blank
    for t in p.tolist():
        if t != prev and t != blank:
            out.append(t - 1)
        prev = t
    return out
