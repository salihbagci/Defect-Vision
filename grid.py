"""Single-pass YOLO-style detector on frozen TextureNet features."""

import torch
from torch import nn
import numpy as np

anchors = torch.tensor([[0.2, 0.2], [0.68, 0.68], [0.7, 0.12], [0.12, 0.7]])


def head():
    return nn.Sequential(
        nn.Conv2d(64, 96, 3, padding=1),
        nn.BatchNorm2d(96),
        nn.SiLU(),
        nn.Conv2d(96, 64, 3, padding=1),
        nn.BatchNorm2d(64),
        nn.SiLU(),
        nn.Conv2d(64, 44, 1),
    )


def decode(y):
    p = y.permute(0, 2, 3, 1).reshape(-1, 6, 6, 4, 11)
    grid = torch.stack(
        torch.meshgrid(torch.arange(6), torch.arange(6), indexing="xy"), -1
    )[:, :, None]
    center = (grid + p[..., :2].sigmoid() * 2 - 0.5) / 6
    radius = anchors * (p[..., 2:4].sigmoid() * 2) ** 2 / 2
    return torch.cat([center - radius, center + radius], -1), p[..., 4], p[..., 5:]


def iou(a, b):
    def area(v):
        return (v[..., 2:] - v[..., :2]).clamp(min=0).prod(-1)

    inter = (
        (torch.minimum(a[..., 2:], b[..., 2:]) - torch.maximum(a[..., :2], b[..., :2]))
        .clamp(min=0)
        .prod(-1)
    )
    return inter / (area(a) + area(b) - inter + 1e-8)


def boxes(pred, threshold=0.30):
    b, o, c = pred
    score, label = c.softmax(-1).max(-1)
    score = score * o.sigmoid()
    m = score >= threshold
    out = []
    for box, s, k in zip(b[m].clamp(0, 1), score[m], label[m]):
        out.append([float(s), int(k), *box.tolist()])
    keep = []
    for row in sorted(out, reverse=True):
        if all(
            r[1] != row[1] or iou(torch.tensor(r[2:]), torch.tensor(row[2:])) < 0.4
            for r in keep
        ):
            keep.append(row)
    return keep[:20]
