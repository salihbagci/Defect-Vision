"""Tune on validation only. Evaluate each fitted pipeline once on held-out samples."""

import sys, torch, numpy as np
from skimage.feature import hog
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from train import evaluate
from torchvision import models
from dataset import load


def compare(path):
    torch.set_num_threads(3)
    X, y, s = load(path)
    a, b, c = [s == key for key in ("train", "val", "test")]

    def fit(name, features, models):
        for m in models:
            m.fit(features[a], y[a])
        model = max(models, key=lambda m: m.score(features[b], y[b]))
        print(name, "val", model.score(features[b], y[b]), flush=True)
        evaluate(name, y[c], model.predict(features[c]))

    H = np.stack(
        [
            hog(im, orientations=9, pixels_per_cell=(12, 12), cells_per_block=(2, 2))
            for im in X
        ]
    )
    fit("HOG-SVM", H, [SVC(C=k) for k in (1, 10)])
    fit(
        "HOG-RF",
        H,
        [RandomForestClassifier(n_estimators=150, random_state=42, n_jobs=2)],
    )
    for name, ctor, weights in [
        (
            "MobileNetV3",
            models.mobilenet_v3_small,
            models.MobileNet_V3_Small_Weights.DEFAULT,
        ),
        ("ResNet18", models.resnet18, models.ResNet18_Weights.DEFAULT),
    ]:
        net = ctor(weights=weights).eval()
        if name == "ResNet18":
            net.fc = torch.nn.Identity()
        else:
            net.classifier = torch.nn.Identity()
        mean = torch.tensor([0.485, 0.456, 0.406])[None, :, None, None]
        std = torch.tensor([0.229, 0.224, 0.225])[None, :, None, None]
        with torch.inference_mode():
            f = torch.cat(
                [
                    net((batch[:, None].float() / 255 - mean) / std)
                    for batch in torch.tensor(X).split(48)
                ]
            ).numpy()
        fit(
            name,
            f,
            [
                make_pipeline(StandardScaler(), LogisticRegression(C=k, max_iter=500))
                for k in (0.01, 0.1, 1)
            ],
        )


if __name__ == "__main__":
    compare(sys.argv[1])
