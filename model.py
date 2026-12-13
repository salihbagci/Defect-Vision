import torch
from torch import nn
from PIL import Image
import numpy as np

LABELS = [
    "crazing",
    "inclusion",
    "patches",
    "pitted_surface",
    "rolled-in_scale",
    "scratches",
]
TR = [
    "Kılcal çatlak",
    "Yabancı madde",
    "Yüzey lekesi",
    "Çukurlaşma",
    "Hadde tufalı",
    "Çizik",
]


def gray(im):
    return np.asarray(
        im.convert("L").resize((96, 96), Image.Resampling.BILINEAR)
    ).copy()


def normalize(x):
    x = x.float()
    return (
        (x - x.mean((-2, -1), keepdim=True))
        / x.std((-2, -1), keepdim=True).clamp(min=3)
    ).clamp(-4, 4)


class TextureNet(nn.Module):
    def __init__(self):
        super().__init__()
        layers = []
        c = 1
        for n in (12, 24, 48, 64):
            layers.extend(
                [
                    nn.Conv2d(c, n, 3, padding=1, bias=False),
                    nn.BatchNorm2d(n),
                    nn.ReLU(),
                    nn.MaxPool2d(2),
                ]
            )
            c = n
        self.features = nn.Sequential(*layers)
        self.head = nn.Sequential(nn.Dropout(0.2), nn.Linear(64, 6))

    def forward(self, x):
        return self.head(self.features(x).mean((2, 3)))


def explain(model, x):
    f = model.features(x)
    scores = model.head(f.mean((2, 3)))
    probs = scores.softmax(1)[0]
    weights = torch.autograd.grad(scores[0, probs.argmax()], f)[0].mean(
        (2, 3), keepdim=True
    )
    cam = (weights * f).sum(1).relu()[0]
    cam = cam / cam.max().clamp(min=1e-8)
    return probs.detach().numpy(), cam.detach().numpy()
