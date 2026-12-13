"""Post-hoc sensitivity check. Never used for model selection."""

import json, csv
from pathlib import Path


def run():
    root = Path("results")
    matches = json.loads((root / "audit.txt").read_text())["matches"]
    flagged = {r["test"] for r in matches}
    with open(root / "split.csv") as f:
        test = [r for r in csv.DictReader(f) if r["split"] == "test"]
    with open(root / "metrics.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "model",
                "correct",
                "n",
                "accuracy",
                "macro_f1",
                "screened_correct",
                "screened_n",
                "screened_accuracy",
            ]
        )
        for name in ["TextureNet", "ResNet18", "MobileNetV3", "HOG-SVM", "HOG-RF"]:
            d = json.loads((root / (name + ".json")).read_text())
            pairs = list(zip(test, d["predictions"], strict=True))
            hits = [int(r["label"]) == p for r, p in pairs if r["file"] not in flagged]
            w.writerow(
                [
                    name,
                    round(d["accuracy"] * len(test)),
                    len(test),
                    d["accuracy"],
                    d["macro_f1"],
                    sum(hits),
                    len(hits),
                    sum(hits) / len(hits),
                ]
            )


if __name__ == "__main__":
    run()
