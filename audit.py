"""Screen cross-split near duplicates via normalized 32px thumbnail correlation."""

import numpy as np
from pathlib import Path
import csv, io, zipfile, json, sys
from PIL import Image


def audit(path):
    with open("results/split.csv") as fp:
        rows = list(csv.DictReader(fp))
    with zipfile.ZipFile(path) as z:
        X = np.stack(
            [
                np.asarray(
                    Image.open(io.BytesIO(z.read(r["file"])))
                    .convert("L")
                    .resize((32, 32)),
                    dtype=np.float32,
                ).flatten()
                for r in rows
            ]
        )
    X -= X.mean(1, keepdims=True)
    X /= np.maximum(1e-8, np.linalg.norm(X, axis=1, keepdims=True))
    train = [i for i, r in enumerate(rows) if r["split"] != "test"]
    test = [i for i, r in enumerate(rows) if r["split"] == "test"]
    sim = X[test] @ X[train].T
    matched = []
    for i, j in enumerate(sim.argmax(1)):
        if sim[i, j] >= 0.98:
            matched.append(
                dict(
                    test=rows[test[i]]["file"],
                    other=rows[train[j]]["file"],
                    score=float(sim[i, j]),
                )
            )
    out = dict(peak=float(sim.max()), matches=matched)
    Path("results/audit.txt").write_text(json.dumps(out, indent=2))
    print("max", out["peak"], "flagged", len(matched))


if __name__ == "__main__":
    audit(sys.argv[1])
